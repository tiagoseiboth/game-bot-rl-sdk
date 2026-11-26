use std::io::{self, Read, Write};

use thiserror::Error;

/// Wire protocol version shared between Rust `bot-bridge` and Python `gamebot_train.bridge`.
pub const PROTOCOL_VERSION: u32 = 1;
const MAX_FRAME_BYTES: usize = 64 * 1024 * 1024;

const TAG_HANDSHAKE_REQ: u8 = 0x01;
const TAG_HANDSHAKE_RESP: u8 = 0x02;
const TAG_RESET_REQ: u8 = 0x03;
const TAG_STEP_RESP: u8 = 0x04;
const TAG_STEP_REQ: u8 = 0x05;
const TAG_CLOSE_REQ: u8 = 0x06;
const TAG_CLOSE_ACK: u8 = 0x07;
const TAG_ERROR_RESP: u8 = 0xFF;

#[derive(Debug, Error)]
pub enum BridgeError {
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),

    #[error("invalid bridge frame: {0}")]
    InvalidFrame(String),

    #[error("UTF-8 decode error: {0}")]
    Utf8(#[from] std::string::FromUtf8Error),

    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
}

/// Multi-agent step observation/reward/termination snapshot transmitted over the training bridge.
#[derive(Debug, Clone, PartialEq)]
pub struct StepSnapshot {
    pub agent_ids: Vec<u64>,
    pub obs: Vec<f32>,
    pub masks: Vec<u8>,
    pub rewards: Vec<f32>,
    pub terminated: Vec<u8>,
    pub truncated: Vec<u8>,
}

/// Binary wire protocol messages exchanged over TCP loopback.
#[derive(Debug, Clone, PartialEq)]
pub enum WireMessage {
    HandshakeReq {
        protocol_version: u32,
    },
    HandshakeResp {
        protocol_version: u32,
        spec_json: String,
    },
    ResetReq {
        seed: u64,
    },
    StepResp(StepSnapshot),
    StepReq {
        num_agents: u32,
        num_discrete_branches: u32,
        continuous_dim: u32,
        discrete: Vec<i32>,
        continuous: Vec<f32>,
    },
    CloseReq,
    CloseAck,
    ErrorResp(String),
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8], BridgeError> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| BridgeError::InvalidFrame("cursor overflow".into()))?;
        if end > self.bytes.len() {
            return Err(BridgeError::InvalidFrame(format!(
                "truncated frame: needed {end} bytes, got {}",
                self.bytes.len()
            )));
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u32(&mut self) -> Result<u32, BridgeError> {
        let b: [u8; 4] = self.take(4)?.try_into().expect("4 bytes");
        Ok(u32::from_le_bytes(b))
    }

    fn read_u64(&mut self) -> Result<u64, BridgeError> {
        let b: [u8; 8] = self.take(8)?.try_into().expect("8 bytes");
        Ok(u64::from_le_bytes(b))
    }

    fn read_i32(&mut self) -> Result<i32, BridgeError> {
        let b: [u8; 4] = self.take(4)?.try_into().expect("4 bytes");
        Ok(i32::from_le_bytes(b))
    }

    fn read_f32(&mut self) -> Result<f32, BridgeError> {
        let b: [u8; 4] = self.take(4)?.try_into().expect("4 bytes");
        Ok(f32::from_le_bytes(b))
    }

    fn read_string(&mut self) -> Result<String, BridgeError> {
        let len = self.read_u32()? as usize;
        let slice = self.take(len)?;
        Ok(String::from_utf8(slice.to_vec())?)
    }
}

pub fn write_message<W: Write>(writer: &mut W, msg: &WireMessage) -> Result<(), BridgeError> {
    let mut body = Vec::with_capacity(256);
    match msg {
        WireMessage::HandshakeReq { protocol_version } => {
            body.push(TAG_HANDSHAKE_REQ);
            body.extend_from_slice(&protocol_version.to_le_bytes());
        }
        WireMessage::HandshakeResp {
            protocol_version,
            spec_json,
        } => {
            body.push(TAG_HANDSHAKE_RESP);
            body.extend_from_slice(&protocol_version.to_le_bytes());
            body.extend_from_slice(&(spec_json.len() as u32).to_le_bytes());
            body.extend_from_slice(spec_json.as_bytes());
        }
        WireMessage::ResetReq { seed } => {
            body.push(TAG_RESET_REQ);
            body.extend_from_slice(&seed.to_le_bytes());
        }
        WireMessage::StepResp(snap) => {
            let n = snap.agent_ids.len();
            let obs_dim = snap.obs.len().checked_div(n).unwrap_or(0);
            let mask_size = snap.masks.len().checked_div(n).unwrap_or(0);
            body.push(TAG_STEP_RESP);
            body.extend_from_slice(&(n as u32).to_le_bytes());
            body.extend_from_slice(&(obs_dim as u32).to_le_bytes());
            body.extend_from_slice(&(mask_size as u32).to_le_bytes());
            for &id in &snap.agent_ids {
                body.extend_from_slice(&id.to_le_bytes());
            }
            for &v in &snap.obs {
                body.extend_from_slice(&v.to_le_bytes());
            }
            body.extend_from_slice(&snap.masks);
            for &r in &snap.rewards {
                body.extend_from_slice(&r.to_le_bytes());
            }
            body.extend_from_slice(&snap.terminated);
            body.extend_from_slice(&snap.truncated);
        }
        WireMessage::StepReq {
            num_agents,
            num_discrete_branches,
            continuous_dim,
            discrete,
            continuous,
        } => {
            body.push(TAG_STEP_REQ);
            body.extend_from_slice(&num_agents.to_le_bytes());
            body.extend_from_slice(&num_discrete_branches.to_le_bytes());
            body.extend_from_slice(&continuous_dim.to_le_bytes());
            body.extend_from_slice(&(discrete.len() as u32).to_le_bytes());
            body.extend_from_slice(&(continuous.len() as u32).to_le_bytes());
            for &d in discrete {
                body.extend_from_slice(&d.to_le_bytes());
            }
            for &c in continuous {
                body.extend_from_slice(&c.to_le_bytes());
            }
        }
        WireMessage::CloseReq => {
            body.push(TAG_CLOSE_REQ);
        }
        WireMessage::CloseAck => {
            body.push(TAG_CLOSE_ACK);
        }
        WireMessage::ErrorResp(err_msg) => {
            body.push(TAG_ERROR_RESP);
            body.extend_from_slice(&(err_msg.len() as u32).to_le_bytes());
            body.extend_from_slice(err_msg.as_bytes());
        }
    }

    let len = u32::try_from(body.len())
        .map_err(|_| BridgeError::InvalidFrame("frame exceeds u32 length".into()))?;
    writer.write_all(&len.to_le_bytes())?;
    writer.write_all(&body)?;
    writer.flush()?;
    Ok(())
}

pub fn read_message<R: Read>(reader: &mut R) -> Result<WireMessage, BridgeError> {
    let mut len_buf = [0u8; 4];
    reader.read_exact(&mut len_buf)?;
    let body_len = u32::from_le_bytes(len_buf) as usize;
    if body_len == 0 || body_len > MAX_FRAME_BYTES {
        return Err(BridgeError::InvalidFrame(format!(
            "invalid frame length: {body_len}"
        )));
    }
    let mut buf = vec![0u8; body_len];
    reader.read_exact(&mut buf)?;

    let tag = buf[0];
    let mut cur = Cursor::new(&buf[1..]);

    let msg = match tag {
        TAG_HANDSHAKE_REQ => WireMessage::HandshakeReq {
            protocol_version: cur.read_u32()?,
        },
        TAG_HANDSHAKE_RESP => WireMessage::HandshakeResp {
            protocol_version: cur.read_u32()?,
            spec_json: cur.read_string()?,
        },
        TAG_RESET_REQ => WireMessage::ResetReq {
            seed: cur.read_u64()?,
        },
        TAG_STEP_RESP => {
            let n = cur.read_u32()? as usize;
            let obs_dim = cur.read_u32()? as usize;
            let mask_size = cur.read_u32()? as usize;
            let mut agent_ids = Vec::with_capacity(n);
            for _ in 0..n {
                agent_ids.push(cur.read_u64()?);
            }
            let mut obs = Vec::with_capacity(n * obs_dim);
            for _ in 0..(n * obs_dim) {
                obs.push(cur.read_f32()?);
            }
            let masks = cur.take(n * mask_size)?.to_vec();
            let mut rewards = Vec::with_capacity(n);
            for _ in 0..n {
                rewards.push(cur.read_f32()?);
            }
            let terminated = cur.take(n)?.to_vec();
            let truncated = cur.take(n)?.to_vec();
            WireMessage::StepResp(StepSnapshot {
                agent_ids,
                obs,
                masks,
                rewards,
                terminated,
                truncated,
            })
        }
        TAG_STEP_REQ => {
            let num_agents = cur.read_u32()?;
            let num_discrete_branches = cur.read_u32()?;
            let continuous_dim = cur.read_u32()?;
            let d_len = cur.read_u32()? as usize;
            let c_len = cur.read_u32()? as usize;
            let mut discrete = Vec::with_capacity(d_len);
            for _ in 0..d_len {
                discrete.push(cur.read_i32()?);
            }
            let mut continuous = Vec::with_capacity(c_len);
            for _ in 0..c_len {
                continuous.push(cur.read_f32()?);
            }
            WireMessage::StepReq {
                num_agents,
                num_discrete_branches,
                continuous_dim,
                discrete,
                continuous,
            }
        }
        TAG_CLOSE_REQ => WireMessage::CloseReq,
        TAG_CLOSE_ACK => WireMessage::CloseAck,
        TAG_ERROR_RESP => WireMessage::ErrorResp(cur.read_string()?),
        other => {
            return Err(BridgeError::InvalidFrame(format!(
                "unknown message tag: 0x{other:02x}"
            )));
        }
    };

    if cur.pos != cur.bytes.len() {
        return Err(BridgeError::InvalidFrame(format!(
            "trailing bytes in frame: {}",
            cur.bytes.len() - cur.pos
        )));
    }
    Ok(msg)
}
