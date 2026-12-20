//! Small helper DSL over candle-onnx's prost-generated ONNX protobuf types.
//!
//! Keeps `decoder.rs` (the transformer-graph emitter) readable: nodes,
//! initializers, and dynamic-dimension value infos are one-liners here.

use candle_onnx::onnx::{
    attribute_proto, tensor_proto, tensor_shape_proto, type_proto, AttributeProto, GraphProto,
    ModelProto, NodeProto, OperatorSetIdProto, TensorProto, TensorShapeProto, TypeProto,
    ValueInfoProto,
};

pub const OPSET_VERSION: i64 = 17;
/// IR version 8 pairs with opset 17 (ONNX 1.13).
pub const IR_VERSION: i64 = 8;

/// A tensor dimension: fixed size or named symbolic (dynamic) dimension.
#[derive(Clone, Debug)]
pub enum Dim {
    Fixed(i64),
    Sym(&'static str),
}

pub fn dims(spec: &[Dim]) -> TensorShapeProto {
    TensorShapeProto {
        dim: spec
            .iter()
            .map(|d| tensor_shape_proto::Dimension {
                denotation: String::new(),
                value: Some(match d {
                    Dim::Fixed(v) => tensor_shape_proto::dimension::Value::DimValue(*v),
                    Dim::Sym(s) => tensor_shape_proto::dimension::Value::DimParam((*s).to_string()),
                }),
            })
            .collect(),
    }
}

fn value_info(name: &str, elem_type: tensor_proto::DataType, shape: &[Dim]) -> ValueInfoProto {
    ValueInfoProto {
        name: name.to_string(),
        doc_string: String::new(),
        r#type: Some(TypeProto {
            denotation: String::new(),
            value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                elem_type: elem_type as i32,
                shape: Some(dims(shape)),
            })),
        }),
    }
}

pub fn attr_i(name: &str, v: i64) -> AttributeProto {
    AttributeProto {
        name: name.to_string(),
        r#type: attribute_proto::AttributeType::Int as i32,
        i: v,
        ..Default::default()
    }
}

pub fn attr_ints(name: &str, v: &[i64]) -> AttributeProto {
    AttributeProto {
        name: name.to_string(),
        r#type: attribute_proto::AttributeType::Ints as i32,
        ints: v.to_vec(),
        ..Default::default()
    }
}

pub fn attr_f(name: &str, v: f32) -> AttributeProto {
    AttributeProto {
        name: name.to_string(),
        r#type: attribute_proto::AttributeType::Float as i32,
        f: v,
        ..Default::default()
    }
}

#[derive(Default)]
pub struct GraphBuilder {
    nodes: Vec<NodeProto>,
    inputs: Vec<ValueInfoProto>,
    outputs: Vec<ValueInfoProto>,
    initializers: Vec<TensorProto>,
    node_counter: usize,
}

impl GraphBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn input_f32(&mut self, name: &str, shape: &[Dim]) {
        self.inputs
            .push(value_info(name, tensor_proto::DataType::Float, shape));
    }

    pub fn output_f32(&mut self, name: &str, shape: &[Dim]) {
        self.outputs
            .push(value_info(name, tensor_proto::DataType::Float, shape));
    }

    /// f32 initializer with data embedded via `raw_data` (little-endian).
    /// OpenVINO's ONNX frontend cannot use an external weights buffer when the
    /// model is read from memory, so everything is embedded.
    pub fn init_f32(&mut self, name: &str, shape: &[i64], data: &[f32]) {
        assert_eq!(
            shape.iter().product::<i64>() as usize,
            data.len(),
            "initializer {name}: shape/data mismatch"
        );
        let mut raw = Vec::with_capacity(data.len() * 4);
        for v in data {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        self.initializers.push(TensorProto {
            name: name.to_string(),
            dims: shape.to_vec(),
            data_type: tensor_proto::DataType::Float as i32,
            raw_data: raw,
            ..Default::default()
        });
    }

    /// i64 initializer — used for Reshape shape operands, Split sizes, etc.
    pub fn init_i64(&mut self, name: &str, shape: &[i64], data: &[i64]) {
        let mut raw = Vec::with_capacity(data.len() * 8);
        for v in data {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        self.initializers.push(TensorProto {
            name: name.to_string(),
            dims: shape.to_vec(),
            data_type: tensor_proto::DataType::Int64 as i32,
            raw_data: raw,
            ..Default::default()
        });
    }

    /// Add a node: `outputs = op(inputs)` with optional attributes.
    pub fn node(
        &mut self,
        op: &str,
        inputs: &[&str],
        outputs: &[&str],
        attrs: Vec<AttributeProto>,
    ) {
        self.node_counter += 1;
        self.nodes.push(NodeProto {
            op_type: op.to_string(),
            name: format!("{op}_{}", self.node_counter),
            input: inputs.iter().map(|s| s.to_string()).collect(),
            output: outputs.iter().map(|s| s.to_string()).collect(),
            attribute: attrs,
            ..Default::default()
        });
    }

    /// Single-output convenience wrapper around [`Self::node`].
    pub fn op(&mut self, op: &str, inputs: &[&str], output: &str) {
        self.node(op, inputs, &[output], vec![]);
    }

    pub fn build(self, graph_name: &str) -> ModelProto {
        ModelProto {
            ir_version: IR_VERSION,
            producer_name: "cobble".to_string(),
            producer_version: env!("CARGO_PKG_VERSION").to_string(),
            opset_import: vec![OperatorSetIdProto {
                domain: String::new(),
                version: OPSET_VERSION,
            }],
            graph: Some(GraphProto {
                name: graph_name.to_string(),
                node: self.nodes,
                input: self.inputs,
                output: self.outputs,
                initializer: self.initializers,
                ..Default::default()
            }),
            ..Default::default()
        }
    }
}

/// Encode a model to bytes suitable for `Core::read_model_from_buffer`.
pub fn encode(model: &ModelProto) -> Vec<u8> {
    use prost::Message;
    model.encode_to_vec()
}
