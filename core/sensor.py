"""
Sensor Integration Module
Handles real-time audio detection from microphone OR Arduino IoT via Serial USB.
Calculates actual decibel levels from microphone input.
Provides real-time intensity levels for vibration/audio feedback.
"""

import threading
import time
import serial
import serial.tools.list_ports
import numpy as np

try:
    import sounddevice as sd
    AUDIO_AVAILABLE = True
except ImportError:
    AUDIO_AVAILABLE = False


class SensorListener:
    """
    Background thread that reads sensor data from:
    1. Microphone (AUDIO mode) - Real-time dB detection from laptop mic
    2. Arduino (SERIAL mode) - Physical sensor via USB
    3. Fallback to SIMULATION mode if both unavailable
    
    dB Range: 0-120 dB SPL (Sound Pressure Level)
    - 0-30 dB: Silence, whisper
    - 30-50 dB: Normal room, office noise
    - 50-70 dB: Normal conversation, vacuum cleaner
    - 70-85 dB: Heavy traffic, loud alarm
    - 85-100 dB: Power drill, lawnmower, chainsaw
    - 100-120 dB: Jet engine, explosion, extreme noise (hearing damage)
    """

    def __init__(self, port=None, baudrate=9600, use_audio=True):
        self.port = port
        self.baudrate = baudrate
        self.current_intensity = 0.0
        self.running = False
        self.thread = None
        self.serial_conn = None
        
        self.mode = "UNKNOWN"  # Will be set to AUDIO, SERIAL, or SIMULATE
        self.use_audio = use_audio
        
        # Audio config
        self.audio_chunk_size = 2048
        self.audio_sample_rate = 44100
        self.audio_stream = None
        self.ref_intensity = 1e-5  # Reference intensity for dB calculation (20 micropascal)

    def start(self):
        """Start the background sensor reading thread."""
        
        # Priority 1: Try real-time audio from microphone
        if self.use_audio and AUDIO_AVAILABLE:
            try:
                self.mode = "AUDIO"
                self.running = True
                self.thread = threading.Thread(target=self._audio_loop, daemon=True)
                self.thread.start()
                print("[✓] Sensor listener started in AUDIO mode (real microphone detection)")
                return
            except Exception as e:
                print(f"[!] Failed to start audio mode: {e}")
                self.mode = "UNKNOWN"
        
        # Priority 2: Try Arduino serial
        if self.port is None:
            self.port = self._find_arduino_port()
        
        if self.port:
            try:
                self.serial_conn = serial.Serial(self.port, self.baudrate, timeout=1)
                self.mode = "SERIAL"
                self.running = True
                self.thread = threading.Thread(target=self._serial_loop, daemon=True)
                self.thread.start()
                print(f"[✓] Sensor listener started in SERIAL mode (Arduino on {self.port})")
                return
            except Exception as e:
                print(f"[!] Failed to start serial on {self.port}: {e}")
        
        # Fallback: No hardware detected
        print("[!] No audio device and no Arduino found.")
        print("[!] Sensor disabled - heat system will not work until audio/Arduino is connected.")
        self.mode = "DISABLED"

    def stop(self):
        """Stop the sensor reading thread."""
        self.running = False
        if self.audio_stream:
            try:
                self.audio_stream.stop()
            except:
                pass
        if self.serial_conn:
            self.serial_conn.close()
        if self.thread:
            self.thread.join(timeout=1)

    def get_current_intensity(self) -> float:
        """Get the latest intensity value in decibels (dB SPL)."""
        return self.current_intensity

    def _find_arduino_port(self) -> str:
        """Auto-detect Arduino serial port."""
        ports = list(serial.tools.list_ports.comports())
        for port in ports:
            if "Arduino" in port.description or "USB" in port.description:
                return port.device
        return None

    def _audio_loop(self):
        """Real-time audio detection from microphone."""
        try:
            # Open audio stream from default microphone
            self.audio_stream = sd.InputStream(
                channels=1,
                samplerate=self.audio_sample_rate,
                blocksize=self.audio_chunk_size,
                latency='low'
            )
            self.audio_stream.start()
            
            while self.running:
                try:
                    # Read audio chunk
                    audio_data, overflowed = self.audio_stream.read(self.audio_chunk_size)
                    
                    if overflowed:
                        print("[!] Audio overflow - buffer too small")
                    
                    # Calculate RMS (Root Mean Square) amplitude
                    audio_array = audio_data.ravel()
                    rms = np.sqrt(np.mean(audio_array ** 2))
                    
                    # Convert RMS to dB SPL (Sound Pressure Level)
                    # dB SPL = 20 * log10(RMS / reference)
                    if rms > 0:
                        db = 20 * np.log10(rms / self.ref_intensity)
                    else:
                        db = 0
                    
                    # Clamp to reasonable range (0-120 dB)
                    self.current_intensity = max(0, min(120, db))
                    
                except Exception:
                    pass
                
                time.sleep(0.05)  # Update every 50ms
        
        except Exception as e:
            print(f"[!] Audio loop error: {e}")
            self.mode = "DISABLED"

    def _serial_loop(self):
        """Background loop to read serial data from Arduino."""
        while self.running:
            try:
                if self.serial_conn and self.serial_conn.in_waiting > 0:
                    line = self.serial_conn.readline().decode('utf-8').strip()
                    # Format: "intensity:50.5" or just "50.5"
                    if ":" in line:
                        parts = line.split(":")
                        if len(parts) == 2:
                            self.current_intensity = float(parts[1])
                    else:
                        self.current_intensity = float(line)
            except (ValueError, UnicodeDecodeError):
                pass
            
            time.sleep(0.05)