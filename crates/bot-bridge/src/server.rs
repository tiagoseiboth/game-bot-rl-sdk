use std::io::{self, Write};
use std::net::{TcpListener, ToSocketAddrs};

use bot_core::BotSpec;

use crate::protocol::{read_message, write_message, BridgeError, WireMessage, PROTOCOL_VERSION};
pub use crate::protocol::StepSnapshot;

/// Interface implemented by any game environment participating in offline Python RL training.
pub trait BridgeGameEnv {
    fn spec(&self) -> &BotSpec;
    fn reset(&mut self, seed: u64) -> StepSnapshot;
    fn step(&mut self, discrete: &[i32], continuous: &[f32]) -> StepSnapshot;
}

/// TCP loopback bridge server exposing a [`BridgeGameEnv`] to the Python PPO trainer.
pub struct BridgeServer {
    listener: TcpListener,
}

impl BridgeServer {
    pub fn bind<A: ToSocketAddrs>(addr: A) -> Result<Self, BridgeError> {
        let listener = TcpListener::bind(addr)?;
        Ok(Self { listener })
    }

    pub fn local_port(&self) -> Result<u16, BridgeError> {
        Ok(self.listener.local_addr()?.port())
    }

    /// Binds to `127.0.0.1:0`, prints `READY <port>\n` on stdout, and serves one trainer connection.
    pub fn serve_stdio_ready<E: BridgeGameEnv>(env: &mut E) -> Result<(), BridgeError> {
        let server = Self::bind("127.0.0.1:0")?;
        let port = server.local_port()?;
        println!("READY {port}");
        io::stdout().flush()?;
        server.serve_single_client(env)
    }

    /// Accepts one client connection and processes `Handshake`, `Reset`, `Step`, and `Close` messages.
    pub fn serve_single_client<E: BridgeGameEnv>(&self, env: &mut E) -> Result<(), BridgeError> {
        let (mut stream, _) = self.listener.accept()?;
        let _ = stream.set_nodelay(true);

        let mut handshaken = false;
        let mut last_num_agents: Option<usize> = None;

        loop {
            let msg = match read_message(&mut stream) {
                Ok(m) => m,
                Err(BridgeError::Io(ref e))
                    if matches!(
                        e.kind(),
                        io::ErrorKind::UnexpectedEof | io::ErrorKind::ConnectionReset
                    ) =>
                {
                    return Ok(());
                }
                Err(err) => return Err(err),
            };

            match msg {
                WireMessage::HandshakeReq { protocol_version } => {
                    if protocol_version != PROTOCOL_VERSION {
                        write_message(
                            &mut stream,
                            &WireMessage::ErrorResp(format!(
                                "protocol version mismatch: server={PROTOCOL_VERSION}, client={protocol_version}"
                            )),
                        )?;
                        continue;
                    }
                    if let Err(err) = env.spec().validate() {
                        write_message(
                            &mut stream,
                            &WireMessage::ErrorResp(format!("invalid env spec: {err}")),
                        )?;
                        continue;
                    }
                    let spec_json = serde_json::to_string(env.spec())?;
                    handshaken = true;
                    write_message(
                        &mut stream,
                        &WireMessage::HandshakeResp {
                            protocol_version: PROTOCOL_VERSION,
                            spec_json,
                        },
                    )?;
                }
                WireMessage::ResetReq { seed } => {
                    if !handshaken {
                        write_message(
                            &mut stream,
                            &WireMessage::ErrorResp("handshake required before reset".into()),
                        )?;
                        continue;
                    }
                    let snap = env.reset(seed);
                    last_num_agents = Some(snap.agent_ids.len());
                    write_message(&mut stream, &WireMessage::StepResp(snap))?;
                }
                WireMessage::StepReq {
                    num_agents,
                    num_discrete_branches,
                    continuous_dim,
                    discrete,
                    continuous,
                } => {
                    if !handshaken {
                        write_message(
                            &mut stream,
                            &WireMessage::ErrorResp("handshake required before step".into()),
                        )?;
                        continue;
                    }
                    let n = num_agents as usize;
                    let expected_branches = env.spec().num_discrete_branches();
                    let expected_cont = env.spec().continuous_dim();
                    if num_discrete_branches as usize != expected_branches
                        || continuous_dim as usize != expected_cont
                        || discrete.len() != n * expected_branches
                        || continuous.len() != n * expected_cont
                        || last_num_agents.is_some_and(|prev| prev != n)
                    {
                        write_message(
                            &mut stream,
                            &WireMessage::ErrorResp(format!(
                                "step action dimension mismatch: n={n}, discrete={}, continuous={}",
                                discrete.len(),
                                continuous.len()
                            )),
                        )?;
                        continue;
                    }
                    let snap = env.step(&discrete, &continuous);
                    last_num_agents = Some(snap.agent_ids.len());
                    write_message(&mut stream, &WireMessage::StepResp(snap))?;
                }
                WireMessage::CloseReq => {
                    write_message(&mut stream, &WireMessage::CloseAck)?;
                    return Ok(());
                }
                other => {
                    write_message(
                        &mut stream,
                        &WireMessage::ErrorResp(format!("unexpected request message: {other:?}")),
                    )?;
                }
            }
        }
    }
}
