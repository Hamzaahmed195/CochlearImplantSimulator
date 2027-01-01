import soundfile as sf
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

st.sidebar.title("Navigation")

st.sidebar.write("""
Welcome to the Cochlear Implant Sound Processing Simulator!

Upload a WAV audio file to explore how speech is analyzed and separated into frequency channels.
""")

st.sidebar.divider()

st.sidebar.subheader("Simulator Status")

st.sidebar.success("Ready to process speech audio!")

st.sidebar.divider()

st.sidebar.subheader("Project Sections")

st.sidebar.markdown("""
- Project Overview
- How It Works
- Speech Analysis
- Frequency Channels 
- Amplitude Envelopes 
- Channel Activity
""")

st.title("Cochlear Implant Sound Processing Simulator")

st.caption("An educational tool for exploring how computers analyze and process speech into frequency channels.")

st.write("Welcome to my Cochlear Implant Simulator!")

st.subheader("Project Overview")

st.write("""
This simulator demonstrates how digital signal processing can be used to analyze speech.

It separates speech into four frequency channels, extracts amplitude envelopes, and displays the activity of each channel.

The goal is to provide a simplified educational demonstration of sound processing concepts related to cochlear implants.
""")

st.subheader("Project Features")

st.markdown("""
- Upload and play speech audio files.
- Visualize speech waveforms.
- Analyze speech frequency components.
- Separate audio into four frequency channels.
- Extract amplitude envelopes.
- Compare simulated channel activity.
- Explore individual channels interactively.
""")

st.subheader("Technologies Used")

st.markdown("""
- **Python:** Main programming language.
- **NumPy:** Numerical calculations and signal processing. 
- **SoundFile:** Loading speech audio files.
- **Matplotlib:** Creating waveform and frequency graphs.
- **Streamlit:** Building the interactive web application.
""")

st.subheader("Educational Disclaimer")

st.write("""
This project is for educational and demonstration purposes only.

It uses simplified digital signal processing techniques to demonstrate how speech can be separated into frequency channels.

It is not a clinical cochlear implant processor and should not be used for medical decisions.
""")

st.subheader("About the Developer")

st.write("""
Developed as a personal learning project to explore Python programming, digital signal processing, and cochlear implant technology.
""")

st.subheader("How It Works")

st.markdown("""
1. **Upload Audio:** Select a WAV speech recording.
2. **Analyze Speech:** View the waveform and frequency spectrum.
3. **Separate Frequencies:** Divide the speech into four frequency channels.
4. **Extract Envelopes:** Measure how the signal strength changes over time.
5. **Explore Activity:** Compare the activity of each frequency channel.
""")

st.divider()

st.header("Try the Simulator")
st.write("Upload a WAV file below to begin analyzing speech.")

uploaded_file = st.file_uploader("Upload a speech audio file", type=["wav"])

st.caption("Supported format: WAV audio files.")

if uploaded_file is not None:
    st.success("Audio file uploaded successfully!")
    st.write("File name:", uploaded_file.name)
    st.audio(uploaded_file)

    uploaded_file.seek(0)
    audio, sample_rate = sf.read(uploaded_file)

    st.write("Sample rate:", sample_rate)
    st.write("Number of samples:", len(audio))
    st.write("Duration:", len(audio) / sample_rate, "seconds")

    time = np.arange(len(audio)) / sample_rate

    st.subheader("Speech Waveform")

    figure, ax = plt.subplots(figsize=(10, 4))

    ax.plot(time, audio)

    ax.set_xlabel("Time (Seconds)")
    ax.set_ylabel("Amplitude")
    ax.set_title("Waveform of Uploaded Speech")

    st.pyplot(figure)
    st.subheader("Speech Frequency Spectrum")

    frequencies = np.fft.rfftfreq(len(audio), 1 / sample_rate)

    magnitude = np.abs(np.fft.rfft(audio)) / len(audio)

    figure, ax = plt.subplots(figsize=(10, 4))

    ax.plot(frequencies, magnitude)

    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude")
    ax.set_title("Frequency Spectrum of Uploaded Speech")

    ax.set_xlim(0, 8000)

    st.pyplot(figure)
    st.subheader("Four Frequency Channels - Individual Signals")
    
    frequencies = np.fft.fftfreq(len(audio), 1 / sample_rate)
    spectrum = np.fft.fft(audio)

    channel_1 = (np.abs(frequencies) >= 100) & (np.abs(frequencies) < 500)
    channel_2 = (np.abs(frequencies) >= 500) & (np.abs(frequencies) < 1000)
    channel_3 = (np.abs(frequencies) >= 1000) & (np.abs(frequencies) < 2000)
    channel_4 = (np.abs(frequencies) >= 2000) & (np.abs(frequencies) <= 4000)
    
    channel_1_sound = np.fft.ifft(spectrum * channel_1).real
    channel_2_sound = np.fft.ifft(spectrum * channel_2).real
    channel_3_sound = np.fft.ifft(spectrum * channel_3).real
    channel_4_sound = np.fft.ifft(spectrum * channel_4).real
   
    figure, axes = plt.subplots(4, 1, figsize=(10, 8))

    axes[0].plot(time[:500], channel_1_sound[:500])
    axes[0].set_title("Channel 1 - 100 to 500 Hz")

    axes[1].plot(time[:500], channel_2_sound[:500])
    axes[1].set_title("Channel 2 - 500 to 1000 Hz")

    axes[2].plot(time[:500], channel_3_sound[:500])
    axes[2].set_title("Channel 3 - 1000 to 2000 Hz")

    axes[3].plot(time[:500], channel_4_sound[:500])
    axes[3].set_title("Channel 4 - 2000 to 4000 Hz")

    axes[3].set_xlabel("Time (seconds)")

    plt.tight_layout()

    st.pyplot(figure)

 

    window_size = 160

    window = np.ones(window_size) / window_size

    channel_1_envelope = np.convolve(np.abs(channel_1_sound), window, mode="same")

    channel_2_envelope = np.convolve(np.abs(channel_2_sound), window, mode="same")

    channel_3_envelope = np.convolve(np.abs(channel_3_sound), window, mode="same")

    channel_4_envelope = np.convolve(np.abs(channel_4_sound), window, mode="same")

    st.subheader("Amplitude Envelopes - All Four Channels")

    figure, axes = plt.subplots(4, 1, figsize=(10, 8))

    axes[0].plot(time, channel_1_envelope)
    axes[0].set_title("Channel 1 Envelope")

    axes[1].plot(time, channel_2_envelope)
    axes[1].set_title("Channel 2 Envelope")

    axes[2].plot(time, channel_3_envelope)
    axes[2].set_title("Channel 3 Envelope")

    axes[3].plot(time, channel_4_envelope)
    axes[3].set_title("Channel 4 Envelope")

    axes[3].set_xlabel("Time (seconds)")

    plt.tight_layout()

    st.pyplot(figure)

    st.subheader("Simulated Channel Activity")

    channel_1_activity = channel_1_envelope
    channel_2_activity = channel_2_envelope
    channel_3_activity = channel_3_envelope
    channel_4_activity = channel_4_envelope

    figure, axes = plt.subplots(4, 1, figsize=(10, 8))

    axes[0].plot(time, channel_1_activity)
    axes[0].set_title("Channel 1 Activity")

    axes[1].plot(time, channel_2_activity)
    axes[1].set_title("Channel 2 Activity")

    axes[2].plot(time, channel_3_activity)
    axes[2].set_title("Channel 3 Activity")

    axes[3].plot(time, channel_4_activity)
    axes[3].set_title("Channel 4 Activity")

    axes[3].set_xlabel("Time (seconds)")

    plt.tight_layout()

    st.pyplot(figure)

    st.subheader("Channel Activity Comparison")

    figure, ax = plt.subplots(figsize=(10, 5))
    
    ax.plot(time, channel_1_activity, label="Channel 1")
    ax.plot(time, channel_2_activity, label="Channel 2")
    ax.plot(time, channel_3_activity, label="Channel 3")
    ax.plot(time, channel_4_activity, label="Channel 4")

    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Activity level")
    ax.set_title("Comparison of All Four Channels")

    ax.legend()
    ax.grid()

    st.pyplot(figure)

    st.subheader("Channel Activity Summary")

    channel_1_max = np.max(channel_1_activity)
    channel_2_max = np.max(channel_2_activity)
    channel_3_max = np.max(channel_3_activity)
    channel_4_max = np.max(channel_4_activity)

    st.write("Channel 1 Maximum Activity:", round(channel_1_max, 6))
    st.write("Channel 2 Maximum Activity:", round(channel_2_max, 6))
    st.write("Channel 3 Maximum Activity:", round(channel_3_max, 6))
    st.write("Channel 4 Maximum Activity:", round(channel_4_max, 6))

    st.subheader("Explore Individual Channels")

    selected_channel = st.selectbox("Choose a frequency channel:", ["Channel 1", "Channel 2", "Channel 3", "Channel 4"])

    if selected_channel == "Channel 1":
        selected_max = channel_1_max

    elif selected_channel == "Channel 2":
        selected_max = channel_2_max

    elif selected_channel == "Channel 3":
        selected_max = channel_3_max

    else:
        selected_max = channel_4_max

    st.write("Selected Channel Maximum Activity:", round(selected_max, 6))

    if selected_channel == "Channel 1":
        selected_activity = channel_1_activity

    elif selected_channel == "Channel 2":
            selected_activity = channel_2_activity

    elif selected_channel == "Channel 3":
            selected_activity = channel_3_activity

    else:
         selected_activity = channel_4_activity

    st.subheader(selected_channel + " Activity Graph")

    figure, ax = plt.subplots(figsize=(10, 4))

    ax.plot(time, selected_activity)

    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Activity Level")
    ax.set_title(selected_channel + " Activity Over Time")

    ax.grid()

    st.pyplot(figure)

    st.subheader("Maximum Activity Comparison")

    channel_names = ["Channel 1", "Channel 2", "Channel 3", "Channel 4"]

    maximum_values = [ channel_1_max, channel_2_max, channel_3_max, channel_4_max]

    figure, ax = plt.subplots(figsize=(10, 5))

    ax.bar(channel_names, maximum_values)

    ax.set_xlabel("Frequency Channels")
    ax.set_ylabel("Maximum Activity")
    ax.set_title("Maximum Activity by Channel")

    ax.grid(axis="y")

    st.pyplot(figure)

    st.subheader("How to Interpret the Results")

    st.write("""
    Each frequency channel represents a different range of sound frequencies.

    The amplitude envelope shows how the strength of the sound changes over time.

    Higher activity means a stronger signal in that channel
    for the uploaded recording.

    This is a simplified educational simulation of sound processing.
    It does not reproduce a clinical cochlear implant processor. 
    """)

st.divider()

st.caption("Cochlear Implant Sound Processing Simulator | Developed as a Python learning project.")
