"""Exchange visible and anticipated orientation and acoustic features with Dory's language stream."""

from ears196 import *
from surface196 import *
from thought195 import question, rejoin
from mind195 import *

NAMES = ["red", "blue", "yellow", "purple", "green", "pink"]
SOUNDS = [
    "chainsaw",
    "clock",
    "fire",
    "baby",
    "dog",
    "helicopter",
    "rain",
    "rooster",
    "waves",
    "sneeze",
]
ASK = [
    "What color is facing me at first?",
    "What color will face me after the turn?",
    "Was that speech, music or sound?",
    "What command did you hear?",
]


class Exchange(nn.Module):
    def __init__(self):
        super().__init__()
        self.question = nn.Sequential(nn.Linear(2560, 48), nn.LayerNorm(48))
        self.join = nn.Sequential(
            nn.Linear(94, 192),
            nn.SiLU(),
            nn.Linear(192, 192),
            nn.SiLU(),
            nn.Linear(192, 2560),
        )

    def forward(self, hidden, payload):
        q = self.question(F.normalize(hidden[:, -1].float()) * 32)
        residual = self.join(torch.cat([payload, q], 1))
        return torch.cat(
            [hidden[:, :-1], hidden[:, -1:] + 0.18 * residual.half()[:, None]], 1
        )


def compose(present, future, heard):
    return torch.cat([present.flatten(1) * 4, future.flatten(1) * 4, heard], 1)


def reply(m, bridge, query, signals):
    hidden = rejoin(m, bridge, query, signals)
    return m.lm_head(hidden)


@torch.no_grad()
def utter(m, query, signals):
    h = question(m, query)
    z = torch.cat(
        [
            reply(m, m.model.layers[34].exchange, h, x).argmax(-1)
            for x in signals.split(16)
        ]
    )
    return [m.tokenizer.decode([i]).strip() for i in z.tolist()]


class DorySense(DoryMind):
    @torch.no_grad()
    def visual_atlas(self):
        if not hasattr(self, "_atlas196"):
            self._atlas196 = self.model.layers[19].material.atlas(256)
        return self._atlas196

    @torch.no_grad()
    def sense(self, images, wave, review=True):
        # The waveform is 16 kHz. The visual input can be a single view or a batch.
        need(
            wave.ndim == 2 and wave.shape[1] % 20480 == 0 and len(images) == len(wave),
            "expected matching audio and image batches",
        )
        z = acoustic(
            self.recognizer.model.encoder, self.mel_bank, wave.reshape(-1, 20480)
        )
        return self.predict(images, z.view(len(wave), -1, 2304).mean(1), review)

    @torch.no_grad()
    def predict(self, images, features, review=True):
        block = self.model.layers[19]
        from loop196 import look

        before = (
            look(block, images, self.visual_atlas())[1]
            if review
            else block.retinal(block.mlp, images)
        )
        heard, movement = block.hearing(block.mlp, features)
        after = block.turn(block.mlp, movement) @ before
        need(torch.isfinite(after).all(), "unstable pose")
        return before, after, heard, movement, compose(before, after, heard)

    @torch.no_grad()
    def transcribe(self, wave):
        # Short, single utterances. The general ASR path is separate from the continuous acoustic movement path.
        need(
            wave.ndim == 1 and 1600 <= len(wave) <= 480000,
            "expected 0.1 to 30 seconds at 16 kHz",
        )
        spect = spectrogram(
            F.pad(wave[None], (0, 480000 - len(wave))), self.mel_bank
        ).half()
        start = [
            "<|startoftranscript|>",
            "<|en|>",
            "<|transcribe|>",
            "<|notimestamps|>",
        ]
        seed = [self.asr_tokenizer.token_to_id(k) for k in start]
        result = []
        h = self.recognizer.model.encoder(spect)
        for i in range(76):
            ids = torch.tensor([seed + result], device=spect.device)
            logits = self.recognizer(
                encoder_outputs=h, decoder_input_ids=ids, use_cache=False
            ).logits[0, -1]
            nxt = int(logits.argmax())
            if nxt >= self.asr_tokenizer.token_to_id("<|endoftext|>"):
                break
            result.append(nxt)
        return self.asr_tokenizer.decode(result).strip()
