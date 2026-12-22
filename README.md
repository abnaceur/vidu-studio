# Vidu Studio

Create a fictional presenter, give it a voice and interrupt it during a conversation. The project combines a local call interface, an administration workspace and scripts for editing a recorded performance.

<p align="center">
  <img src="docs/portfolio/vidu.webp" width="552" alt="A miniature presenter inside a violet phone with a floating voice waveform.">
</p>

[Animated 3D illustration](docs/portfolio/vidu.mp4) · [Call controls](call/README.md) · [Production workflow](PRODUCTION.md) · [Upstream model](https://github.com/shengshu-ai/Vidu-S3)

The four-second animation illustrates the project. It was rendered in Blender. This source edition includes the original [portrait](assets/presenter.png), [script](script.json) and [edit decisions](edit.json). It excludes model weights, engine files, private voices and generated takes.

## Explore the code

| Area | Start here |
| --- | --- |
| Live conversation | [Call server and UI](call/) for the session, microphone and interruption controls |
| Spoken performance | [Voice script](scripts/voice.py) for preparing a line and its timing |
| Animation | [Avatar adapter](scripts/avatar.py) for selecting an inference backend |
| Final edit | [Finishing script](scripts/finish.py) for assembling takes and captions |

## Set up a local workspace

Use Node.js 20 or newer, Python 3 with virtual environments, Bash and FFmpeg. Review [the installer](call/setup.sh) and its model downloads before running it. AI features need a configured local assistant CLI. Browser sharing also needs Brave.

```sh
npm ci --ignore-scripts
npm run setup:call
npm run admin:setup
npm start
```

Use the local administration address printed by the installer to create a profile. Provide portrait media and a voice you have permission to use. The call guide includes workstation-specific examples that depend on recordings prepared separately. A fresh checkout does not contain those recordings.

## Verify and reuse

Run `npm test` for the production scripts. Run `npm run test:call` after preparing the Python environment and required media. Use test data and keep local workspace files, credentials and voice references outside version control.

This project is based on Vidu S3. Review the [Community Model License](docs/vidu/LICENSE), [notices](docs/vidu/NOTICE) and [third-party terms](docs/vidu/THIRD_PARTY_NOTICES.md) before using upstream materials or distributing outputs. Keep the generated-content identifiers on any rendered footage.
