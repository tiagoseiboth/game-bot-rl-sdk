use std::net::TcpStream;
use std::thread;

use bot_bridge::protocol::{read_message, write_message, WireMessage, PROTOCOL_VERSION};
use bot_bridge::server::{BridgeGameEnv, BridgeServer, StepSnapshot};
use bot_core::{ActionSpec, BotSpec, DefaultSafeAction};

struct ToyHybridEnv {
    spec: BotSpec,
    tick: u32,
}

impl ToyHybridEnv {
    fn new() -> Self {
        Self {
            spec: BotSpec {
                obs_dim: 3,
                action_spec: ActionSpec::Hybrid {
                    discrete_branches: vec![2],
                    continuous_dim: 2,
                    low: vec![-1.0, -1.0],
                    high: vec![1.0, 1.0],
                },
                action_labels: vec!["idle".into(), "dash".into()],
                default_safe_action: DefaultSafeAction {
                    discrete: vec![0],
                    continuous: vec![0.0, 0.0],
                },
            },
            tick: 0,
        }
    }
}

impl BridgeGameEnv for ToyHybridEnv {
    fn spec(&self) -> &BotSpec {
        &self.spec
    }

    fn reset(&mut self, seed: u64) -> StepSnapshot {
        self.tick = 0;
        let base = (seed % 10) as f32;
        StepSnapshot {
            agent_ids: vec![1, 2],
            obs: vec![base, 1.0, 0.0, base + 1.0, -1.0, 0.5],
            masks: vec![1, 1, 1, 0],
            rewards: vec![0.0, 0.0],
            terminated: vec![0, 0],
            truncated: vec![0, 0],
        }
    }

    fn step(&mut self, discrete: &[i32], continuous: &[f32]) -> StepSnapshot {
        self.tick += 1;
        let r0 = discrete[0] as f32 + continuous[0];
        let r1 = discrete[1] as f32 + continuous[2];
        let done = u8::from(self.tick >= 2);
        StepSnapshot {
            agent_ids: vec![1, 2],
            obs: vec![
                self.tick as f32,
                continuous[0],
                continuous[1],
                self.tick as f32,
                continuous[2],
                continuous[3],
            ],
            masks: vec![1, 1, 1, 1],
            rewards: vec![r0, r1],
            terminated: vec![done, done],
            truncated: vec![0, 0],
        }
    }
}

#[test]
fn handshake_reset_step_close_round_trip_preserves_multi_agent_tensors() {
    let server = BridgeServer::bind("127.0.0.1:0").unwrap();
    let port = server.local_port().unwrap();

    let handle = thread::spawn(move || {
        let mut env = ToyHybridEnv::new();
        server.serve_single_client(&mut env).unwrap();
    });

    let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
    write_message(
        &mut stream,
        &WireMessage::HandshakeReq {
            protocol_version: PROTOCOL_VERSION,
        },
    )
    .unwrap();
    match read_message(&mut stream).unwrap() {
        WireMessage::HandshakeResp {
            protocol_version,
            spec_json,
        } => {
            assert_eq!(protocol_version, PROTOCOL_VERSION);
            let parsed: BotSpec = serde_json::from_str(&spec_json).unwrap();
            assert_eq!(parsed.obs_dim, 3);
            assert_eq!(parsed.continuous_dim(), 2);
        }
        other => panic!("unexpected response: {other:?}"),
    }

    write_message(&mut stream, &WireMessage::ResetReq { seed: 4 }).unwrap();
    match read_message(&mut stream).unwrap() {
        WireMessage::StepResp(snap) => {
            assert_eq!(snap.agent_ids, vec![1, 2]);
            assert_eq!(snap.obs, vec![4.0, 1.0, 0.0, 5.0, -1.0, 0.5]);
            assert_eq!(snap.masks, vec![1, 1, 1, 0]);
        }
        other => panic!("unexpected response: {other:?}"),
    }

    write_message(
        &mut stream,
        &WireMessage::StepReq {
            num_agents: 2,
            num_discrete_branches: 1,
            continuous_dim: 2,
            discrete: vec![1, 0],
            continuous: vec![0.25, -0.5, -0.75, 0.5],
        },
    )
    .unwrap();
    match read_message(&mut stream).unwrap() {
        WireMessage::StepResp(snap) => {
            assert_eq!(snap.rewards, vec![1.25, -0.75]);
            assert_eq!(snap.terminated, vec![0, 0]);
        }
        other => panic!("unexpected response: {other:?}"),
    }

    write_message(&mut stream, &WireMessage::CloseReq).unwrap();
    assert!(matches!(read_message(&mut stream).unwrap(), WireMessage::CloseAck));

    handle.join().unwrap();
}

#[test]
fn rejects_mismatched_protocol_version() {
    let server = BridgeServer::bind("127.0.0.1:0").unwrap();
    let port = server.local_port().unwrap();

    let handle = thread::spawn(move || {
        let mut env = ToyHybridEnv::new();
        let _ = server.serve_single_client(&mut env);
    });

    let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
    write_message(
        &mut stream,
        &WireMessage::HandshakeReq {
            protocol_version: 999,
        },
    )
    .unwrap();
    match read_message(&mut stream).unwrap() {
        WireMessage::ErrorResp(msg) => assert!(msg.contains("protocol")),
        other => panic!("expected ErrorResp, got {other:?}"),
    }
    drop(stream);
    handle.join().unwrap();
}

#[test]
fn rejects_step_with_wrong_action_dimensions() {
    let server = BridgeServer::bind("127.0.0.1:0").unwrap();
    let port = server.local_port().unwrap();

    let handle = thread::spawn(move || {
        let mut env = ToyHybridEnv::new();
        server.serve_single_client(&mut env).unwrap();
    });

    let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
    write_message(
        &mut stream,
        &WireMessage::HandshakeReq {
            protocol_version: PROTOCOL_VERSION,
        },
    )
    .unwrap();
    let _ = read_message(&mut stream).unwrap();

    write_message(&mut stream, &WireMessage::ResetReq { seed: 1 }).unwrap();
    let _ = read_message(&mut stream).unwrap();

    write_message(
        &mut stream,
        &WireMessage::StepReq {
            num_agents: 2,
            num_discrete_branches: 1,
            continuous_dim: 2,
            discrete: vec![0], // missing second agent!
            continuous: vec![0.0; 4],
        },
    )
    .unwrap();
    match read_message(&mut stream).unwrap() {
        WireMessage::ErrorResp(msg) => assert!(msg.contains("dimension") || msg.contains("length")),
        other => panic!("expected ErrorResp, got {other:?}"),
    }

    write_message(&mut stream, &WireMessage::CloseReq).unwrap();
    assert!(matches!(read_message(&mut stream).unwrap(), WireMessage::CloseAck));
    handle.join().unwrap();
}
