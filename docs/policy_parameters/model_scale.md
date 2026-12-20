# Fixed model-scale layouts

The supported scales select explicit architecture layouts in [model_scale.py](../../swarmbots/learn/presets/model_scale.py). Hidden widths are fixed declarations, independent of task shapes. Parameter counting and width fitting are inspection tools, never part of policy construction.

| Canonical name | Main budget | NOP budget | Base version |
| --- | ---: | ---: | --- |
| `2.5M NOP0.75M` | 2.5M | 0.75M | `2.5+0.75M-v1` |
| `5M-2L NOP1M` (default) | 5M | 1M | `5M-2L+1M-v1` |
| `5M-3L NOP1M` | 5M | 1M | `5M-3L+1M-v1` |
| `10M-3L NOP2M` | 10M | 2M | `10M-3L+2M-v1` |
| `10M-4L NOP2M` | 10M | 2M | `10M-4L+2M-v1` |
| `10M-5L NOP2M` | 10M | 2M | `10M-5L+2M-v1` |

Short names omit the NOP suffix. `model_scale=None` (CLI `--model-scale custom`) enables explicit-width builders. Fixed `mat_qcx`, `mat_qcx__shared` and `mat_qcx__no_nop` use the `-v2` suffix at each scale. Older one-block checkpoints require the original code revision.

## Component allocation

MAT, MAPPO, SAC, TD3 and DDPG assign approximately 40% of the base main budget to the actor. Most observation encoders use 80–90% of the actor allocation. Feed-forward MAT-QCX reallocates some of this capacity to a second decoder block. The attention in one decoder block, recurrent memory, detached actor-state conditioning and reception gates have separate allowances. NOP and frozen targets are counted separately.

| Component | Common structure | Method-specific operation |
| --- | --- | --- |
| Actor observation embeddings | Same local/global MLP dimensions and output width | Public inputs only; normalization/activation settings retain each family's configuration |
| Actor encoder blocks | Same feature width, block count and two-hidden-layer local FF MLP | Attention, or an additional `D -> 2D -> D` residual MLP for local actors |
| Action generation | Common encoder and output widths | Two decoder blocks for feed-forward MAT-QCX, one decoder or residual MLP block for other token actors |
| Critic observation encoder | Common feature width and block count | Attention or expanding Deep Set communication. Shared policies use public latents in place of local observations. Q encoders additionally receive actions. |
| Pooled V/Q readouts | Projection, two Deep Set interactions, masked mean and two regression hidden layers | Each pooled V or Q head has the same architecture and widths; single critics omit the second head |
| NOP | Common projection, transition and predictor layouts within a budget | Source adapters follow actual source-feature widths |

The depth label counts blocks in each encoder. A `2L` shared policy executes two public blocks for action selection. Value estimation continues through two private critic blocks. The action head and decoder have separate depth settings. At a given scale and depth, the token-based methods retain common actor and critic feature widths. Feed-forward (FF) layer widths can differ.

Decentralized encoders retain the same block count and FF widths; each missing attention operation receives a local residual MLP with the same leading parameter count, approximately `4D²`. This preserves the allocation between ordinary FF processing and the processing assigned to communication, while local replacements remain independent across agents. Critic readout interactions and actor head blocks are reported separately from encoder depth. Plain PPO retains its flattened MLP baseline.

## Actor encoder and action-generation layouts

| Layout | Actor width D | Encoder blocks | Standard encoder FF widths | MLP head hidden width | QCX feature width | One-block QCX FF width | Original MAT FF hidden width |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 2.5M | 176 | 2 | `[360,360]` | 416 | 128 | 256 | 320 |
| 5M-2L | 256 | 2 | `[512,512]` | 512 | 160 | 392 | 472 |
| 5M-3L | 212 | 3 | `[424,424]` | 616 | 160 | 432 | 512 |
| 10M-3L | 304 | 3 | `[608,608]` | 672 | 192 | 560 | 656 |
| 10M-4L | 264 | 4 | `[536,536]` | 776 | 192 | 600 | 696 |
| 10M-5L | 240 | 5 | `[472,472]` | 856 | 192 | 628 | 724 |

MAPPO uses the same local encoder blocks as MAT-DEC and decentralized off-policy actors. The standard FF widths in this table also apply to MAT-IND, Original MAT and recurrent MAT. The following table specifies the exceptions for feed-forward MAT-QCX and the private critics of the shared presets.

MAT-IND, MAT-DEC, MAPPO and independent SAC/TD3/DDPG actors share a generic per-agent [residual MLP](../../swarmbots/learn/nn_components/residual_mlp.py) head. It computes `x = x + Linear2(GELU(Linear1(LayerNorm(x))))`, with a constant D-wide residual stream and a `D -> H -> D` branch, then a final LayerNorm and the action distribution/readout. There is no activation after the residual addition and no separate context or encoder-memory branch. At `5M-2L`, one `256 -> 512 -> 256` block plus final normalization uses 263,936 parameters before the action distribution. Custom-width builders retain their explicit MLP layouts unless a `ResidualMLPConfig` is supplied.

### Shared encoders and feed-forward MAT-QCX

In `mappo__shared`, `mat_ind__shared` and `mat_qcx__shared`, the policy, value and NOP losses update one public observation encoder. Its parameters count once toward the actor budget. The critic receives the encoder output in place of the local observation, together with the original public global and privileged inputs. The NOP model receives public features and recorded actions. The actor never reads critic features. In shared MAPPO, each robot's encoder processes only its own observation and public task variables. Cross-agent processing occurs in the private training branches.

The independent and shared versions of each method have identical actors under the same seed and construction settings. The private critic FF widths compensate for the wider input. At `5M-2L` on PO Wall Medium the shared versions add 288 main parameters per method, while the NOP input adapter uses 31,744 fewer parameters. Critic inputs, effective value depth and prediction features all change, so comparisons include more than the effect of additional encoder gradients.

| Layout | Feed-forward MAT-QCX encoder FF widths | FF width in each QCX decoder block | Private critic FF width for all three shared presets |
| --- | --- | ---: | ---: |
| 2.5M | `[232,232]` | 256 | 504 |
| 5M-2L | `[360,360]` | 400 | 702 |
| 5M-3L | `[304,304]` | 432 | 608 |
| 10M-3L | `[480,480]` | 592 | 852 |
| 10M-4L | `[428,428]` | 616 | 760 |
| 10M-5L | `[376,376]` | 632 | 684 |

At `5M-2L`, the two-block MAT-QCX decoder projects encoder queries `256 → 160` and actions `A → 160`. Each block projects concatenated context `320 → 160`, performs causal context attention and cross-attention to the full 256-wide encoder memory, and applies a `160 → 400 → 160` FF branch. Both attentions have four heads of width 40. Final normalization and a `160 → 256` projection with GELU precede the action readouts. On PO Wall Medium the actor has 1,308,704 encoder parameters and 939,240 action-generation parameters, or 2,247,944 in total.

| Layout | QCX attention per block | Original MAT decoder attention |
| --- | ---: | ---: |
| 2.5M | 144,384 | 132,096 |
| 5M-2L | 236,800 | 206,080 |
| 5M-3L | 222,720 | 206,080 |
| 10M-3L | 339,456 | 296,448 |
| 10M-4L | 324,096 | 296,448 |
| 10M-5L | 314,880 | 296,448 |

Counts include attention projections and biases. The inspector includes both blocks in decoder attention and in the actor total. At `5M-2L`, feed-forward MAT-QCX uses 473,600 decoder attention parameters, of which 236,800 are above the base budget. The narrower encoder accommodates the second block.

### Five-million encoder-depth comparison

`5M-2L` and `5M-3L` use 256- and 212-wide actor features, respectively, with two and three actor encoder blocks. All token-based actor families follow these widths and depths, including decentralized and off-policy actors. Critic depth also increases from two to three blocks; NOP and plain PPO's shared architecture retain their budget-specific layouts.

### Ten-million encoder-depth comparison

The 10M actor and critic encoder depths are three, four and five blocks. Actor streams use widths 304, 264 and 240; critic streams use 440, 384 and 348. Attention and local actors use the same widths and encoder block counts within each layout. The NOP core retains three blocks at every depth. Base main counts and encoder processing ratios stay comparable as encoder widths and FF widths change together.

## Critic layouts

| Layout | Encoder width | Blocks | Encoder FF hidden width | Each V/Q readout width |
| --- | ---: | ---: | ---: | ---: |
| 2.5M | 248 | 2 | 528 | 128 |
| 5M-2L | 380 | 2 | 748 | 128 |
| 5M-3L | 316 | 3 | 632 | 128 |
| 10M-3L | 440 | 3 | 892 | 192 |
| 10M-4L | 384 | 4 | 784 | 192 |
| 10M-5L | 348 | 5 | 700 | 192 |

Each pooled V and Q readout has the same feature widths, two interaction blocks and two regression hidden layers. Within each readout interaction, the local hidden width is twice the feature width: 256 for a 128-wide head and 384 for a 192-wide head. Expanded messages retain width `5D/4`. This gives approximately equal local and global parameter counts, excluding normalization and optional gates. Twin critics add a second ordinary head to the shared encoder. Single V and DDPG critics have fewer parameters by approximately one Q head; their remaining components are not enlarged to compensate. Observation/action conditioning can cause small encoder-count differences. Original MAT retains token-wise value prediction and pooling, with a separately sized value MLP matching one ordinary head. On WallEasy, critic-role counts match within 1% after accounting for the extra twin-Q head.

Pooled V/Q heads expose Deep Set message width, local updates, gates and normalization. Shared critic encoders expose message width and gates through the interaction config, while the surrounding encoder config owns LayerNorm and local FF processing; the nested communication module omits duplicate normalization and uses a residual update. Explicit nested off-policy encoder/head configs retain these structural controls; fixed scales choose their standard feature widths and block counts. Low-level flattened MLP critics also use the same per-head width for single and twin configurations. Independent twin encoders duplicate capacity without resizing either encoder.

## Recurrence

Recurrent MAT-IND and TMASAC add memory, temporal adapters and normalization to their feed-forward backbones. Fixed `mat_qcx__lstm` retains the standard MAT encoder and one decoder block. Comparing it with feed-forward MAT-QCX also changes the encoder FF widths and decoder depth. The custom-width TMASAC builder retains its configurable inter-module MLP structure.

Recurrent MAT adds memory to both actor and critic encoders. Default recurrent TMASAC adds actor memory and conditions a feed-forward critic on detached actor state. Their memory placement and critic information paths therefore differ, even when the same recurrent cell family is selected.

| Layout | MAT actor LSTM memory | TMASAC LSTM memory | TMASAC sLSTM memory |
| --- | ---: | ---: | ---: |
| 2.5M | 176 | 136 | 224 |
| 5M-2L | 208 | 168 | 264 |
| 5M-3L | 168 | 136 | 224 |
| 10M-3L | 280 | 184 | 288 |
| 10M-4L | 248 | 160 | 256 |
| 10M-5L | 216 | 144 | 232 |

TMASAC uses narrower dense LSTM memory than headwise sLSTM memory to match complete main counts within 0.5% on WallEasy. Memory widths use multiples of eight rather than single-unit tuning. Temporal projections and detached critic-state adapters follow the actual memory width. Per-layer temporal specifications follow encoder depth; fixed actor and critic depths agree, while custom layouts can select different depths.

The optional recurrent TD3 critic uses the same per-layer memory width as recurrent MAT's critic: 192/256/208/256/220/196 across the six layouts. Enabling it adds memory to the unchanged critic backbone and retains the ordinary Q heads. Different recurrence placements remain complete-method comparisons; their total added capacity need not be identical.

## Comparability limits

Plain PPO remains a shared, flattened MLP baseline: half-shared actor/critic attribution is an accounting convention, and its internals do not match the token-based families. Converting it to independent token encoders would change the baseline architecture. Original MAT retains a distinct value readout. Attention and Deep Set communication have similar parameter budgets but different mixing behavior. A local MLP replaces communication capacity without adding inter-agent information. Q heads receive actions; V heads do not. Recurrence and gates are explicit added capacity, and optional independent encoders duplicate the full encoder.

Matched parameter counts do not establish matched compute, effective capacity or optimization. Autoregressive generation, recurrent unrolls and NOP transitions reuse parameters. Comparisons use the same task shapes and structural overrides, with component, main, auxiliary and frozen-target counts reported separately. `use_nop=False` preserves the complete main architecture.

## Expanding and gated Deep Set interactions

A token has width D; the pooled message has width M=5D/4. The global branch is pre-norm, `D -> M -> activation -> masked mean -> M -> activation -> D`, followed by residual addition. The final projection is linear and bias-free. A separately normalized local FF residual follows, matching the transformer block. For shared critic encoders, the two families execute the same local FF module implementation.

The expanding communication branch has approximately `2DM + M² = 4.0625D²` weights, compared with attention's `4D²`; biases and normalization are excluded from this approximation. This controls parameter allocation, not expressive power or runtime.

The optional `maddpg__gated_deepset_critic`, `matd3__gated_deepset_critic`, and `masac__gated_deepset_critic` presets retain the standard dimensions and add feature-wise reception gates only in the critic encoder. Their private Q heads remain ordinary Deep Sets with the same architecture as the corresponding ungated presets. Each gate receives the normalized local token and processed global message, uses a D/4-wide hidden layer and sigmoid outputs, and selects M-dimensional message features before compression. Gate parameters are additional capacity; no other component is shrunk. Pooling remains shared, so gating does not recover receiver-specific sender selection.

`deepset_interaction_config` exposes `message_dim`, local `hidden_dims`, `gated`, `gate_hidden_dim`, and `gate_input_dim_cap`. The optional `gate_input_dim_cap` defaults to `None`, using all features. A positive cap takes the first `min(D, cap)` local features and first `min(M, cap)` processed global-message features as gate inputs. Gate outputs still cover all M message features. `gate_hidden_dim` remains independent: changing the input cap does not resize the hidden layer or rebalance other components. Ignoring biases, a capped gate with hidden width H has `H * (min(D, cap) + min(M, cap) + M)` weights, compared with `H * (D + 2M)` for full inputs.

For example, `policy_kwargs={"deepset_interaction_config": {"gated": True, "gate_input_dim_cap": 256, "gate_hidden_dim": 128}}` sets the input cap and hidden width independently. For off-policy Deep Set presets, `gated` controls the encoder. The separate `critic_deepset_head_gating` builder option defaults to `False` and controls reception gates in the off-policy Q heads independently. `policy_kwargs={"critic_deepset_head_gating": True}` enables head gating for ablations, with or without a gated encoder; enabled head gates use the same cap and hidden-width overrides. Fixed-scale configs record the resolved encoder and head settings, including message and gate dimensions. Explicit low-level configurations can intentionally depart from these defaults.

## Common NOP core

| Component | 2.5M | 5M-2L / 5M-3L | 10M-3L / 10M-4L / 10M-5L |
| --- | --- | --- | --- |
| Latent / transition width | 128 | 192 | 256 |
| Transition FF hidden widths | `[512]` | `[384]` | `[384]` |
| Transition blocks / heads | 2 / 4 | 2 / 4 | 3 / 4 |
| Source bridge hidden widths | `[256,256]` | `[256,256]` | `[320,320]` |
| Predictor hidden widths | `[192,192]` | `[192,192]` | `[256,256]` |

The common 10M NOP uses 256-dimensional latents and attention, with one 384-wide hidden layer in each transition FF MLP (`256 → 384 → 256`). The three residual attention/MLP blocks provide depth, while each MLP expands intermediate features. This retains the approximately 2M auxiliary budget. All three 10M encoder-depth choices use this same three-block NOP architecture; the policy encoder depth does not change NOP depth. The transition MLP depth is recorded as `num_feedforward_hidden_layers` in transition-model metadata and configured through `transition_model_num_feedforward_hidden_layers` in both NOP wrappers.

Only the source adapter input depends on the policy encoder width. Independent MAT, MAPPO and off-policy presets attach NOP to critic features. Shared MAPPO, shared MAT and plain PPO attach it to the shared encoder. `use_nop=False` preserves main-policy dimensions. Explicit actor-plus-critic NOP creates two auxiliary models rather than shrinking each to fit one allowance. NOP widths remain independent of prediction-target and action dimensions, while input/output matrices account for task-dependent count differences.

## Registry, counts and checkpoints

`list_variants()` lists the core presets. `list_variants(include_hidden=True)` also lists two NOP controls (`mat_qcx__no_nop`, `tmasac__no_nop`) and the three gated Deep Set presets. The [available-variant reference](../learning.md#select-a-variant-and-task) describes the baseline families.

Preset modifiers follow a double underscore, as in `mat_qcx__lstm` and `matd3__deepset_critic`. Training, recording, and inspection accept the same names.

Checkpoints record resolved actor/critic configs and the layout version. Loading requires the current checkpoint format, task, distribution, NOP settings, architecture and observation layout. Resume earlier feed-forward MAT-QCX training runs on their original code revision. Initializing the full actor before the critic also changes the optimizer parameter order for custom widths.

Generate current counts using the [inspector commands](README.md) or [architecture diagrams](diagrams/README.md). Observation/action dimensions and padded agent slots can affect actual counts, particularly for flattened PPO; the hidden layouts stay fixed across tasks.

```bash
swarmbots-inspect-policies --model-scale 5M-2L --output-dir docs/policy_parameters/generated/5M-2L
swarmbots-diagram-policies
```

## Experimental comparisons

The cleanest comparisons hold the learner, action distribution, NOP settings and task shapes fixed. The controls below refer to the fixed-scale layouts with common structural settings. Custom-width mode (`model_scale=None`) can select different encoder/head structures and needs a separate component comparison.

| Comparison | Controlled components | Intended difference |
| --- | --- | --- |
| `mat_ind` / `mat_dec` | Critic, action head, actor FF layout and training defaults | Actor attention versus matched local MLP processing |
| `mat_dec` / `mappo__deepset_critic` | Local actor structure and V readout | Attention versus Deep Set critic communication |
| `tmasac` / `tmasac_dec`; `tmatd3` / `tmatd3_dec` | Critic, actor/head budgets and learner settings | Actor communication |
| `tmasac_dec` / `masac__deepset_critic`; `tmatd3_dec` / `matd3__deepset_critic` | Local actor and private Q heads | Critic communication |
| `mat_ind` / `mat_qcx` | Encoder feature width and depth, critic, distribution and learner settings | Autoregressive conditioning, narrower encoder FF layers and additional attention capacity |
| Each `__shared` preset / its independent counterpart | Actor architecture and initial weights, nominal main budget and learner settings | Shared representation, private critic inputs and FF widths, auxiliary gradient paths |
| Ordinary / gated Deep Set presets | Backbone widths/depth, actor and private heads | Additional reception gates and their parameters |
| NOP enabled / disabled within one variant | Complete main-policy architecture | Auxiliary objective and its encoder gradients |

Feature layers share initialization gains, with smaller gains for action/value outputs. Attention retains Xavier initialization; matching gains does not imply identical feature variance across architectures. High-level PPO components use a common base learning rate unless `algorithm_kwargs["parameter_lr_multipliers"]` supplies explicit component-specific rates.

At fixed scales with matching seeds and settings, `mat_dec` and `mappo__deepset_critic` have identical actor encoders, action heads, and distribution weights. QCX context-token normalization defaults to enabled; `MATNormalizationConfig.normalize_context_tokens` overrides it for learned context features.

The off-policy critic-communication pairs also preserve identical complete actor weights under matching seeds/settings: `tmasac_dec` with `masac__deepset_critic`, and `tmatd3_dec` with `matd3__deepset_critic`. TD3's target actors match as well.

Independent MLP heads and QCX share pre-norm residual processing, but QCX applies a final projection/activation after its decoder normalization. Original MAT retains its post-normalized decoder and token-wise V readout. These choices can produce different feature variances and gradient paths despite matching initialization gains and parameter budgets. Original MAT is a complete baseline, not an isolated decoder ablation. The shared flattened PPO backbone also changes parameter sharing and NOP gradient routing. Cross-learner comparisons measure complete methods: PPO, SAC and TD3/DDPG retain different objectives, policy distributions, replay/on-policy data use and optimizer schedules.

Plain PPO uses joint-agent likelihood ratios and KL, whereas MAT/MAPPO clip per-agent ratios. Identical clipping ranges and KL targets therefore do not imply identical effective trust regions or adaptive learning-rate signals. Plain PPO is a complete architecture/objective baseline.

Depth choices use narrower actor and critic streams with more encoder blocks, preserving the repeated blocks' FF/communication parameter ratios and comparable main budgets. Action-head hidden widths compensate for the narrower actor streams. These are matched-budget encoder-depth comparisons, not pure depth ablations. QCX decoder attention decreases with actor width because its memory projections consume encoder features; Original MAT's decoder-attention allowance stays constant within each budget tier.

TMASAC/TMATD3 use centralized attention actors. Compare their decentralized `*_dec` controls against MASAC/MATD3 to isolate critic communication; comparing the primary centralized variants also changes actor communication. The detached actor-state critic bridge adds both capacity and input information, so canonical recurrent off-policy presets are not actor-only recurrence ablations.

Parameter matching does not match compute or data reuse. Recurrent replay counts sequences; feed-forward replay counts transitions. A recurrent batch has `batch_size × learning_steps` nominal learning positions before masking, with burn-in positions adding computation without scored losses. `replay_exposure` controls average scored replay uses per collected transition after learning starts. Each cycle executes `replay_exposure × collected_transitions / learning_positions_per_batch` updates. This must be a positive whole number; incompatible configurations fail before environment allocation. There is no fractional scheduling or pending credit. Equal exposure still leaves differences in temporal correlation, state reconstruction and optimizer batch structure.

The default off-policy batch budget is 1,024 learning positions, independent of environment count and rollout length. Feed-forward learners sample 1,024 transitions. Recurrent learners convert the budget to `ceil(1024 / learning_steps)` whole sequences, with a minimum of one sequence, after applying the learning-horizon override. The default 64-step horizon uses 16 sequences. Registered presets use `replay_exposure=8.0` for both learner types. At 1,024 environments and a one-step rollout this gives eight updates per cycle; 2,048 environments give sixteen. Training targets high CUDA parallelism. If too few environments would produce fractional updates, increase the environment count to a compatible workload, starting with the default 1,024 environments. Parallelism, batch size and recurrent horizon changes must preserve an integral update count. Update timing and batch correlation can still change.

Learning horizons that do not divide 1,024 round up by less than one sequence. Horizons longer than 1,024 require at least one complete sequence. An explicit `algorithm_kwargs["batch_size"]` keeps its learner-specific meaning: transitions for feed-forward learners and sequences for recurrent learners. An explicit `replay_exposure` override changes data reuse; batch size and `rollout_steps_per_iteration` determine how those uses are grouped into optimizer updates. Burn-in remains additional computation and is excluded from the learning-position budget.

Off-policy presets share optimization, replay, and NOP defaults listed in the [training reference](../learning.md#customize-training). TD3 retains delayed actor/target updates and smoothing; DDPG retains a single critic without delay or smoothing. Equal target mixing coefficients therefore do not imply equal target-update frequencies.

At the default 1,024 environments, feed-forward replay switches from random exploration to the policy once it reaches 10,000 transitions. Recurrent presets extend random exploration through at least one full burn-in and learning sequence per environment. The default 96 vector steps cover 98,304 transitions. Collection proceeds in rollout chunks, and recurrent updates also require a segment with a stored start state. For a controlled comparison, set the same explicit `learning_starts` for both methods and record the actual first update and update count.

Recurrent MAT inherits the four-step on-policy rollout default, which also sets its TBPTT sequence length. Hidden state persists across rollouts, but gradients traverse only the current unroll and there is no separate burn-in stage. Longer-memory comparisons need an explicitly chosen rollout/unroll length; a result with the short default does not establish the value of longer-horizon memory.

The declared three-step NOP horizon also does not guarantee equal auxiliary exposure. A four-step PPO rollout has only `4 + 3 + 2 = 9` valid future-target positions before episode cuts, while replay can supply longer complete windows. Recurrent replay scores complete prediction windows inside its learning segment; critic NOP skips its first transition when the encoded inputs already contain the executed action. NOP comparisons therefore hold the learner and rollout/replay protocol fixed, or report scored origins/future positions alongside the horizon. Longer PPO rollouts reduce truncation at rollout boundaries.

Comparing `mat_ind` with `mappo__deepset_critic` changes both actor and critic communication; the `mat_dec` control separates those changes. The smallest NOP tier uses approximately 0.67–0.69M parameters on WallEasy against its nominal 0.75M allowance. Hidden widths remain fixed across tasks, so task-specific measured counts accompany these budget labels.

Independent training seeds estimate uncertainty; evaluation seeds are not training replicas. A complete comparison record contains training/evaluation seeds, resolved hyperparameters, model-scale versions and source provenance, alongside measured main/NOP counts, temporal horizons, replay exposure and first-update timing. Training metadata records the construction seed/options, resolved environment settings and Git commit/dirty-source hash before updates start. Evaluation seeds, measured exposure and first-update timing remain part of the experiment report.
