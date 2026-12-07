# This is an implementation of activation steering in [chuanqisun's](https://github.com/chuanqisun) Spaceship IDE.
- modal used to host llm
- available script for neuron detection
- live steering with runtime hook
- will add usage instructions shortly
---
# 🕹️ Spaceship IDE

Steer your ideas in realtime, space pilot style!

![Screencast](./extra/screencast.gif)

## Demos

Watch on [Instagram](https://www.instagram.com/reels/DfyQPhFtW-z/) and [YouTube](https://www.youtube.com/watch?v=3WmNLWUmcnY). You can try the simulator at [https://chuanqisun.github.io/spaceship/](https://chuanqisun.github.io/spaceship/) with the option to go live with your API keys for Cerebras and Gemini. Keys stay in your browser local storage. Do it at your own risk.

## Conjecture

> In the near future, LLM and Decision Models will reach 60 FPS interactivity.

When that happens, what new interaction paradigms will unlock? This project demonstrates plausible and desirable interactions for that future.

1. **Focus monitor**: can we visualize what LLM is paying attention to, and use that to guide human's focus towards what's important?

   ![focus monitor](./extra/clips/focus-monitor.gif)

2. **Attention lock**: can we force LLM to pay more attention to specific phrases so as to bias its future behavior?

   ![attention lock](./extra/clips/attention-lock.gif)

3. **Future Vector Steering**: can we decompose the task into eigenvectors, independently tune each, and re-compose them to influence the incoming text?

   ![future steering](./extra/clips/future-steering.gif)

4. **Realtime re-generation**: when text generation is cheap and fast, can we explore alternative futures by scrubbing?

   ![realtime regeneration](./extra/clips/realtime-regeneration.gif)

## Vector steering

With `vector on` in the tray, future vector steering is real: the text is written by a model you can reach inside, and each future knob adds a vector to its residual stream as the tokens are generated. Nothing about a knob is written into a prompt. The knob's swing and reach scale the vector continuously, and every change re-steers the text within a token, reusing the model's cached states for everything before the main knob.

```sh
pip install -r server/requirements.txt   # torch with CUDA if you have a GPU
python server/steering_server.py --model Qwen/Qwen2.5-1.5B-Instruct   # Qwen/Qwen2.5-0.5B-Instruct on a CPU
npm run dev                              # then click "vector off" in the tray and engage
```

Vector steering is independent of flight mode: it replaces the text, the knobs' menu and the realization score, and leaves the rest simulated or live as `mode` says.

### Identifying a model's vectors

Any decoder-only model that `AutoModelForCausalLM` loads can be plugged in with `--model`; nothing is tuned by hand per model. For a dimension such as tension, the model reads the same neutral passages told the story is relaxed, then told it is strained, and three things are measured:

1. the direction: the difference between the passages' mean hidden states under the two instructions;
2. the block: where adding that difference to the model best reproduces what the instruction did to its predictions, searched once per model;
3. the scale: the multiple of the difference that reproduces the instruction best.

```sh
python server/identify.py --model Qwen/Qwen2.5-1.5B-Instruct
python server/identify.py --model Qwen/Qwen2.5-1.5B-Instruct --dimension "humor: dry .. slapstick" --dimension "weather: rain | snow | sun"
```

```
tension  (block 16 of 28)
  toward high: scale 2.0, norm 2.919, fidelity 55%
    promotes   pistol, froze, gun, whispers, hoodie, blood, abandoned, stomach
    suppresses kettle, smiled, noon, greeted, gentle, cozy, garden, hills
```

`fidelity` is the share of the instruction's effect that the vector alone recovers, and `promotes` and `suppresses` are the words it makes the model predict more and less: together they say whether a vector was found and what it does. A low fidelity means a weak vector: the model does not follow instructions (GPT-2 scores 4%), or the dimension needs a fuller description in `server/catalog.py`. Vectors are kept in `server/vectors/` per model, and `GET /vectors` lists the ones a running server has identified.

### Plugging in another service

The app only knows a steering service by its address and an optional key, both set in the `vector` dialog, so the same server on a rented GPU, or an adapter in front of a provider that exposes activations, plugs in by URL. A service answers three requests (typed in `src/llm/steering.ts`):

| Request            | Body                                     | Answer                                               |
| ------------------ | ---------------------------------------- | ---------------------------------------------------- |
| `POST /complete`   | `{ prefix, leads, controls }`            | the continuation of `prefix`, streamed as plain text |
| `POST /dimensions` | `{ text, leads, taken }`                 | `{ dimensions }`: what it can steer, not yet `taken` |
| `POST /realize`    | `{ context, sentences, asked, control }` | `{ realizations: [{ index, confidence }] }`          |

`node scripts/check-steering-service.mjs [endpoint]` checks a service against the protocol and prints its steered text for every dimension. Inside the reference server, `server/hooked_model.py` is the only module that touches the model, so another way of reaching activations is a second implementation of it.

## Design process

I used Claude Code for most of the implementation but stayed hands-on for the UI/UX. I iterate using interactive style swatch, a technique where I prompt AI to give me diverse options of designs, I provide feedback, and it iterates. You can see the design artifacts in the [extra page](https://chuanqisun.github.io/spaceship/extra/style-1.html).

To achieve the realtime experience, I have to use agreesive speculative generation and manage cache invalidation based on user interactions. For example, when the main knob moves backward, I have to empty future texts and cancel ongoing requests. There are many considerations like this throughout the system and that took a lot of human judgement - claude didn't one shot them.

## Theory

I'm currently focusing on systems that help human shape ideas in realtime. This project is a small step towards my [upcoming thesis](https://code.chuanqisun.com/master-thesis/) at the MIT Media Lab, where I investigate how semantic and symoblic systems can be coupled to enhance human creativity, agency, and joy of craft.

## Citation

If you build on this work, please cite it as:

```bibtex
@misc{sun2026spaceship,
  author       = {Sun, Chuanqi},
  title        = {Spaceship {IDE}: Steer Your Ideas in Realtime, Space Pilot Style},
  year         = {2026},
  publisher    = {GitHub},
  howpublished = {\url{https://github.com/chuanqisun/spaceship}},
  note         = {Demo: \url{https://chuanqisun.github.io/spaceship/}}
}
```
