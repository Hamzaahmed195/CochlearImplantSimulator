import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt

# Load the audio file
audio, sample_rate = sf.read("sample_speech.wav")

# Convert stereo audio to mono if necessary
if audio.ndim == 2: audio = np.mean(audio, axis=1)

# Create time values
time = np.arange(len(audio)) / sample_rate

# Display the speech waveform
plt.figure(figsize=(10, 5))

plt.plot(time, audio)

plt.title("Waveform of Loaded Speech")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.grid()

plt.show()

print("Audio loaded successfully!")
print("Sample rate:", sample_rate)
print("Duration:", len(audio) / sample_rate, "seconds")

# Analyze the audio frequencies
frequencies = np.fft.fftfreq(len(audio), 1 / sample_rate)
spectrum = np.fft.fft(audio)

# Display the speech frequency spectrum

positive_frequencies = np.fft.rfftfreq(len(audio), 1 / sample_rate)
magnitude = np.abs(np.fft.rfft(audio)) / len(audio)

plt.figure(figsize=(10, 5))

plt.plot(positive_frequencies, magnitude)

plt.title("Frequency Spectrum of Speech")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude")
plt.xlim(0, 8000)
plt.grid()

plt.show()

# Create four frequency filters
channel_1 = (np.abs(frequencies) >= 100) & (np.abs(frequencies) < 500)

channel_2 = (np.abs(frequencies) >= 500) & (np.abs(frequencies) < 1000)

channel_3 = (np.abs(frequencies) >= 1000) & (np.abs(frequencies) < 2000)

channel_4 = (np.abs(frequencies) >= 2000) & (np.abs(frequencies) <= 4000)

# Seperate the audio into four channels
channel_1_sound = np.fft.ifft(spectrum * channel_1).real
channel_2_sound = np.fft.ifft(spectrum * channel_2).real
channel_3_sound = np.fft.ifft(spectrum * channel_3).real
channel_4_sound = np.fft.ifft(spectrum * channel_4).real

# Display the four channels
plt.figure(figsize=(10, 8))

plt.subplot(4, 1, 1)
plt.plot(time[:500], channel_1_sound[:500])
plt.title("Channel 1 - 100 to 500 Hz")

plt.subplot(4, 1, 2)
plt.plot(time[:500], channel_2_sound[:500])
plt.title("Channel 2 - 500 to 1000 Hz")

plt.subplot(4, 1, 3)
plt.plot(time[:500], channel_3_sound[:500])
plt.title("Channel 3 - 1000 to 2000 Hz")

plt.subplot(4, 1, 4)
plt.plot(time[:500], channel_4_sound[:500])
plt.title("Channel 4 - 2000 to 4000 Hz")

plt.xlabel("Time (seconds)")
plt.tight_layout()
plt.show()

# Create a smoothing window
window_size = 160
window = np.ones(window_size) / window_size

# Extract amplitude envelopes
envelope_1 = np.convolve(np.abs(channel_1_sound), window, mode="same")
envelope_2 = np.convolve(np.abs(channel_2_sound), window, mode="same")
envelope_3 = np.convolve(np.abs(channel_3_sound), window, mode="same")
envelope_4 = np.convolve(np.abs(channel_4_sound), window, mode="same")

# Display the four amplitude envelopes
plt.figure(figsize=(10, 8))

plt.subplot(4, 1, 1)
plt.plot(time[:5000], envelope_1[:5000])
plt.title("Channel 1 Amplitude Envelope")

plt.subplot(4, 1, 2)
plt.plot(time[:5000], envelope_2[:5000])
plt.title("Channel 2 Amplitude Envelope")

plt.subplot(4, 1, 3)
plt.plot(time[:5000], envelope_3[:5000])
plt.title("Channel 3 Amplitude Envelope")

plt.subplot(4, 1, 4)
plt.plot(time[:5000], envelope_4[:5000])
plt.title("Channel 4 Amplitude Envelope")

plt.xlabel("Time (seconds)")
plt.tight_layout()
plt.show()

# Simulate channel_activity
activity_1 = envelope_1
activity_2 = envelope_2
activity_3 = envelope_3
activity_4 = envelope_4

print("Channel 1 maximum:", np.max(activity_1))
print("Channel 2 maximum:", np.max(activity_2))
print("Channel 3 maximum:", np.max(activity_3))
print("Channel 4 maximum:", np.max(activity_4))

# Display all four channel activities together
plt.figure(figsize=(10, 5))

plt.plot(time, activity_1, label="Channel 1")
plt.plot(time, activity_2, label="Channel 2")
plt.plot(time, activity_3, label="Channel 3")
plt.plot(time, activity_4, label="Channel 4")

plt.title("Comparison of Four Channel Activities")
plt.xlabel("Time (seconds)")
plt.ylabel("Activity level")

plt.legend()
plt.grid()

plt.show()

print("Choose a channel to view:")
print("1. Channel 1 (100-500 Hz)")
print("2. Channel 2 (500-1000 Hz)")
print("3. Channel 3 (1000-2000 Hz)")
print("4. Channel 4 (2000-4000 Hz)")

choice = input("Enter channel number (1-4): ")

selected_activity = None
channel_name = ""

if choice == "1":
    selected_activity = activity_1
    channel_name = "Channel 1"

elif choice == "2":
    selected_activity = activity_2
    channel_name = "Channel 2"

elif choice == "3":
    selected_activity = activity_3
    channel_name = "Channel 3"

elif choice == "4":
    selected_activity = activity_4
    channel_name = "Channel 4"

else:
    print("Invalid channel selection.")

# Display the selected channel
if selected_activity is not None:
    plt.figure(figsize=(10, 5))
    plt.plot(time, selected_activity)
    plt.title(channel_name + " Activity")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Activity level")
    plt.grid()
    plt.show()
    