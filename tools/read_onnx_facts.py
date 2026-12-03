"""Read the facts of an ONNX model that go into a go2kin model facts file.

Prints, and writes as JSON with --out: the file's SHA-256, its input and output
names, shapes and element types, and, for a detector, the NMS branch rtmlib
0.0.16 takes and the constants of an in-graph NMS.

rtmlib 0.0.16 (tools/object_detection/yolox.py, YOLOX.postprocess) takes the
"graph" branch when the last dimension of the first output is 5 (NMS inside the
ONNX graph) and the "python" branch when it is 4 or greater than 5 (NMS in
rtmlib's own Python code).

For the graph branch the script requires exactly one ONNX NonMaxSuppression
node whose max_output_boxes_per_class, iou_threshold and score_threshold
inputs are constants (initializers or Constant nodes). It also reports the
TopK before the NMS (pre-NMS top k), the TopK after it (keep top k, read only
in the form K = min(c, n) built by Less/Where, as mmdeploy exports it), the
number of classes (from shape inference) and constant rows concatenated to the
output after the NMS. Anything not in that form is reported as unreadable and
the script exits with status 2: the facts are then not certain.

Usage (in the go2kin-core env; needs the dev extra `onnx`):
    python tools/read_onnx_facts.py <model.onnx> --kind detector|pose [--out facts.json]
"""

import argparse
import json
import sys
from pathlib import Path

import onnx
from onnx import numpy_helper

from go2kin_core.formats.hashing import sha256_file


class Unreadable(Exception):
    """The graph is not in a form whose constants can be read with certainty."""


def _value_info(v):
    t = v.type.tensor_type
    return {
        "name": v.name,
        "shape": [d.dim_value if d.HasField("dim_value") else d.dim_param for d in t.shape.dim],
        "dtype": onnx.helper.tensor_dtype_to_np_dtype(t.elem_type).name,
    }


class Graph:
    def __init__(self, model):
        self.g = model.graph
        self.inits = {i.name: numpy_helper.to_array(i) for i in self.g.initializer}
        self.producer = {o: n for n in self.g.node for o in n.output}
        self.consumers = {}
        for n in self.g.node:
            for i in n.input:
                self.consumers.setdefault(i, []).append(n)
        inferred = onnx.shape_inference.infer_shapes(model).graph
        self.shapes = {v.name: _value_info(v)["shape"] for v in
                       list(inferred.value_info) + list(inferred.input) + list(inferred.output)}

    def constant(self, name):
        """Value of a tensor that is an initializer or a Constant node's output, else None."""
        if name in self.inits:
            return self.inits[name]
        node = self.producer.get(name)
        if node is not None and node.op_type == "Constant" and not node.input:
            for a in node.attribute:
                if a.name == "value":
                    return numpy_helper.to_array(a.t)
        return None

    def scalar(self, name, what):
        value = self.constant(name)
        if value is None or value.size != 1:
            raise Unreadable(f"{what} (tensor {name!r}) is not a single constant")
        return value.reshape(-1)[0].item()

    def upstream(self, names):
        """All nodes the given tensors depend on."""
        seen, stack, nodes = set(), list(names), []
        while stack:
            name = stack.pop()
            node = self.producer.get(name)
            if node is None or id(node) in seen:
                continue
            seen.add(id(node))
            nodes.append(node)
            stack.extend(i for i in node.input if i)
        return nodes

    def downstream(self, names):
        """All nodes that depend on the given tensors."""
        seen, stack, nodes = set(), list(names), []
        while stack:
            name = stack.pop()
            for node in self.consumers.get(name, []):
                if id(node) in seen:
                    continue
                seen.add(id(node))
                nodes.append(node)
                stack.extend(node.output)
        return nodes

    def min_constant(self, name):
        """c if `name` is Where(Less(c, n), c, n) with c constant (= min(c, n)), else None."""
        node = self.producer.get(name)
        while node is not None and node.op_type in ("Reshape", "Unsqueeze", "Squeeze", "Cast"):
            node = self.producer.get(node.input[0])
        if node is None or node.op_type != "Where":
            return None
        cond = self.producer.get(node.input[0])
        if cond is None or cond.op_type != "Less":
            return None
        c_name, n_name = cond.input
        if node.input[1] != c_name or node.input[2] != n_name:
            return None
        c = self.constant(c_name)
        return None if c is None or c.size != 1 else c.reshape(-1)[0].item()


def nms_facts(model, outputs):
    """NMS branch and, for the graph branch, the in-graph NMS constants."""
    last = outputs[0]["shape"][-1]
    if not isinstance(last, int):
        raise Unreadable(f"last dimension of output {outputs[0]['name']!r} is not fixed: {last!r}")
    if last == 5:
        branch = "graph"
    elif last == 4 or last > 5:
        branch = "python"
    else:
        raise Unreadable(f"last dimension of output {outputs[0]['name']!r} is {last}: no rtmlib branch")
    facts = {"nms_branch": branch, "output_last_dim": last}
    if branch == "python":
        return facts

    graph = Graph(model)
    nms_nodes = [n for n in graph.g.node if n.op_type == "NonMaxSuppression"]
    if len(nms_nodes) != 1:
        raise Unreadable(f"expected exactly one NonMaxSuppression node, found {len(nms_nodes)}")
    nms = nms_nodes[0]
    if nms.domain not in ("", "ai.onnx"):
        raise Unreadable(f"NonMaxSuppression is in domain {nms.domain!r}, not the standard ONNX domain")
    if len(nms.input) != 5:
        raise Unreadable(f"NonMaxSuppression has {len(nms.input)} inputs, expected 5")
    center = [a for a in nms.attribute if a.name == "center_point_box"]
    facts["nms_node"] = nms.name or nms.output[0]
    facts["nms_center_point_box"] = onnx.helper.get_attribute_value(center[0]) if center else 0
    facts["nms_max_output_boxes_per_class"] = graph.scalar(nms.input[2], "max_output_boxes_per_class")
    facts["nms_iou_threshold"] = graph.scalar(nms.input[3], "iou_threshold")
    facts["nms_score_threshold"] = graph.scalar(nms.input[4], "score_threshold")
    scores_shape = graph.shapes.get(nms.input[1])
    facts["num_classes"] = scores_shape[1] if scores_shape and isinstance(scores_shape[1], int) else None

    pre = [n for n in graph.upstream(nms.input[:2]) if n.op_type == "TopK"]
    pre_k = [graph.constant(n.input[1]) for n in pre]
    if any(k is None or k.size != 1 for k in pre_k):
        raise Unreadable("a TopK before the NMS has no constant K")
    facts["pre_nms_top_k"] = [k.reshape(-1)[0].item() for k in pre_k]

    after = graph.downstream(nms.output)
    post = [n for n in after if n.op_type == "TopK"]
    keep = []
    for n in post:
        c = graph.min_constant(n.input[1])
        if c is None:
            constant_k = graph.constant(n.input[1])
            if constant_k is None or constant_k.size != 1:
                raise Unreadable("a TopK after the NMS has a K that is neither a constant nor min(constant, n)")
            c = constant_k.reshape(-1)[0].item()
        keep.append(c)
    facts["keep_top_k"] = keep
    rows = []
    for n in after:
        if n.op_type == "Concat":
            for i in n.input:
                value = graph.constant(i)
                if value is not None:
                    rows.append({"node": n.name or n.output[0], "value": value.tolist()})
    facts["constants_concatenated_after_nms"] = rows
    return facts


def read_facts(path, kind):
    path = Path(path).resolve()
    model = onnx.load(str(path))
    facts = {
        "file": path.name,
        "sha256": sha256_file(path),
        "opset": {o.domain or "ai.onnx": o.version for o in model.opset_import},
        "producer": f"{model.producer_name} {model.producer_version}".strip(),
        "inputs": [_value_info(v) for v in model.graph.input
                   if v.name not in {i.name for i in model.graph.initializer}],
        "outputs": [_value_info(v) for v in model.graph.output],
    }
    if kind == "detector":
        facts["filtering"] = nms_facts(model, facts["outputs"])
    return facts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("onnx_file", type=Path)
    parser.add_argument("--kind", required=True, choices=("detector", "pose"))
    parser.add_argument("--out", type=Path, help="write the facts as JSON to this file")
    args = parser.parse_args(argv)
    try:
        facts = read_facts(args.onnx_file, args.kind)
    except Unreadable as exc:
        print(f"{args.onnx_file}: NMS not readable with certainty: {exc}", file=sys.stderr)
        return 2
    text = json.dumps(facts, indent=2)
    print(text)
    if args.out is not None:
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
