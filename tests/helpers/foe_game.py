"""The made-up corridor of ``spike_game`` with somebody at every door (T-833). No game's facts."""

from __future__ import annotations

from spike_game import DOOR_EVERY, FULL, HEALTH, LEVEL, LIVES, Spikes

FOE, SHOWN, FOE_FULL = 0x31, 0x33, 40
BEAT, BEATS, HIT, BLOW = 4, 8, 8, 4  # frames, beats, what a hit takes, and what a miss costs


class Guards(Spikes):
    """The door opens only once who stands there has had no health left for a beat. B hits them
    on some of every eight beats, for 8 of 40; on the others they hit back, for 4 of 24."""

    def __init__(self, open_on: tuple[int, ...] = (2, 3, 4, 5)) -> None:
        super().__init__()
        self.open_on = open_on
        self.ram[FOE], self.ram[SHOWN] = FOE_FULL, FULL * 2
        self.down_at = 0  # the frame of the last hit on the latest of them

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            level, at_door = self.ram[LEVEL], self.x % DOOR_EVERY == DOOR_EVERY - 2
            names = {b.name.split()[-1] for b in self.held}
            if at_door and (self.ram[FOE] or self.frame < self.down_at + BEAT):
                if self.ram[FOE] and self.frame % BEAT == 0 and "B" in names:
                    self._strike(self.frame // BEAT % BEATS)
                self.frame += 1
            else:
                super()._do_advance_frames(1)
            if self.ram[LEVEL] != level:
                self.ram[FOE] = FOE_FULL
            self.ram[SHOWN] = self.ram[HEALTH] * 2  # the player's own, as it is drawn

    def _strike(self, beat: int) -> None:
        if beat in self.open_on:
            self.ram[FOE] -= HIT
            self.down_at = self.frame
            return
        self.ram[HEALTH] -= BLOW
        if self.ram[HEALTH] == 0:
            self.ram[LIVES], self.ram[HEALTH] = self.ram[LIVES] - 1, FULL


__all__ = ["FOE", "FOE_FULL", "SHOWN", "Guards"]
