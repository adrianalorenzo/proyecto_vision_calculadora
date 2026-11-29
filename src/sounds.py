import os

# ---------------------------------------------------------------
# Sound effects and background music (pygame.mixer).
# If pygame is not installed or there is no audio device,
# everything still works, just without sound.
# ---------------------------------------------------------------

sounds_folder = "../assets/sounds"
effect_names = ["click", "card_ok", "error", "locked", "unlock", "correct", "point", "game_over", "record", "reset",
               "start", "tick", "point2", "empty"]
effects_volume = 0.6
music_volume = 0.25

effects = {}
enabled = False
music_on = False         # the music can be turned off with the m key
current_music = None     # music.wav (menu), music_mm.wav (Mental Math) or music_versus.wav (Versus)

try:
    os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
    import pygame
    pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
    for name in effect_names:
        effects[name] = pygame.mixer.Sound(os.path.join(sounds_folder, f"{name}.wav"))
        effects[name].set_volume(effects_volume)
    enabled = True
except Exception as error:
    print("No sound:", error)


def play(name: str):
    if enabled and name in effects:
        effects[name].play()


def play_music(name: str):
    # Changes the background loop (nothing happens if it is already playing this one)
    global current_music
    if not enabled or name == current_music:
        return
    current_music = name
    pygame.mixer.music.load(os.path.join(sounds_folder, f"{name}.wav"))
    pygame.mixer.music.set_volume(music_volume)
    pygame.mixer.music.play(-1)
    if not music_on:
        pygame.mixer.music.pause()


def start_music():
    # Called when the system is unlocked: menu music on
    global music_on
    music_on = True
    play_music("music")


def toggle_music():
    global music_on
    if not enabled:
        return
    if current_music is None:
        start_music()
        return
    music_on = not music_on
    if music_on:
        pygame.mixer.music.unpause()
    else:
        pygame.mixer.music.pause()
