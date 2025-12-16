#include <algorithm>
#include <cstdint>
#include <cmath>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

// Helpers
static void print_vec(const std::string& name, const std::vector<int>& v) {
    std::cout << name << " = [";
    for (size_t i = 0; i < v.size(); ++i) {
        std::cout << v[i];
        if (i + 1 != v.size()) std::cout << ", ";
    }
    std::cout << "]\n";
}

// LPC: model S[i] ≈ S[i-1]  (delta coding)
std::vector<int> lpc_delta_encode(const std::vector<int>& s) {
    if (s.empty()) return {};
    std::vector<int> d;
    d.reserve(s.size());
    d.push_back(s[0]);
    for (size_t i = 1; i < s.size(); ++i) {
        d.push_back(s[i] - s[i - 1]);
    }
    return d;
}

std::vector<int> lpc_delta_decode(const std::vector<int>& d) {
    if (d.empty()) return {};
    std::vector<int> s;
    s.reserve(d.size());
    s.push_back(d[0]);
    for (size_t i = 1; i < d.size(); ++i) {
        s.push_back(s.back() + d[i]);
    }
    return s;
}

// LPC: model S[i] ≈ (S[i-1]+S[i-2]+S[i-3]+S[i-4]) / 4
std::vector<int> lpc_avg4_encode(const std::vector<int>& s) {
    constexpr int h = 4;
    if (s.size() <= h) return s;
    std::vector<int> code;
    code.reserve(s.size());
    for (int i = 0; i < h; ++i) code.push_back(s[i]);

    for (size_t i = h; i < s.size(); ++i) {
        int64_t sum = 0;
        for (int k = 1; k <= h; ++k) sum += s[i - k];
        int pred = static_cast<int>(sum / h);
        code.push_back(s[i] - pred);
    }
    return code;
}

std::vector<int> lpc_avg4_decode(const std::vector<int>& code) {
    constexpr int h = 4;
    if (code.size() <= h) return code;
    std::vector<int> s;
    s.reserve(code.size());
    for (int i = 0; i < h; ++i) s.push_back(code[i]);

    for (size_t i = h; i < code.size(); ++i) {
        int64_t sum = 0;
        for (int k = 1; k <= h; ++k) sum += s[s.size() - k];
        int pred = static_cast<int>(sum / h);
        s.push_back(pred + code[i]);
    }
    return s;
}

// Subband Coding (SC), lossless integer variant: Sum/Diff
struct Subband {
    std::vector<int> sum;
    std::vector<int> diff;
    std::optional<int> last;
};

Subband sc_sumdiff_encode(const std::vector<int>& s) {
    Subband out;
    const size_t n = s.size();
    out.sum.reserve(n / 2);
    out.diff.reserve(n / 2);

    size_t i = 0;
    for (; i + 1 < n; i += 2) {
        int64_t su = static_cast<int64_t>(s[i]) + static_cast<int64_t>(s[i + 1]);
        int64_t di = static_cast<int64_t>(s[i]) - static_cast<int64_t>(s[i + 1]);
        out.sum.push_back(static_cast<int>(su));
        out.diff.push_back(static_cast<int>(di));
    }
    if (i < n) out.last = s[i];
    return out;
}

std::vector<int> sc_sumdiff_decode(const Subband& sb) {
    std::vector<int> s;
    s.reserve(sb.sum.size() * 2 + (sb.last ? 1 : 0));

    for (size_t i = 0; i < sb.sum.size(); ++i) {
        const int su = sb.sum[i];
        const int di = sb.diff[i];
        s.push_back((su + di) / 2);
        s.push_back((su - di) / 2);
    }
    if (sb.last) s.push_back(*sb.last);
    return s;
}

// WAV writer
static void write_u16_le(std::ofstream& out, uint16_t v) {
    out.put(static_cast<char>(v & 0xFF));
    out.put(static_cast<char>((v >> 8) & 0xFF));
}
static void write_u32_le(std::ofstream& out, uint32_t v) {
    out.put(static_cast<char>(v & 0xFF));
    out.put(static_cast<char>((v >> 8) & 0xFF));
    out.put(static_cast<char>((v >> 16) & 0xFF));
    out.put(static_cast<char>((v >> 24) & 0xFF));
}

void write_wav_pcm16_mono(const std::string& path,
                          const std::vector<int16_t>& samples,
                          uint32_t sampleRate) {
    const uint16_t numChannels = 1;
    const uint16_t bitsPerSample = 16;
    const uint16_t blockAlign = static_cast<uint16_t>(numChannels * (bitsPerSample / 8));
    const uint32_t byteRate = sampleRate * blockAlign;
    const uint32_t dataSize = static_cast<uint32_t>(samples.size() * sizeof(int16_t));
    const uint32_t riffSize = 4 + (8 + 16) + (8 + dataSize);

    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("Cannot open output file: " + path);

    out.write("RIFF", 4);
    write_u32_le(out, riffSize);
    out.write("WAVE", 4);

    out.write("fmt ", 4);
    write_u32_le(out, 16);
    write_u16_le(out, 1);
    write_u16_le(out, numChannels);
    write_u32_le(out, sampleRate);
    write_u32_le(out, byteRate);
    write_u16_le(out, blockAlign);
    write_u16_le(out, bitsPerSample);

    out.write("data", 4);
    write_u32_le(out, dataSize);
    out.write(reinterpret_cast<const char*>(samples.data()), dataSize);
}

std::vector<int16_t> generate_sine(double freqHz, double seconds, uint32_t sampleRate) {
    const size_t n = static_cast<size_t>(seconds * sampleRate);
    std::vector<int16_t> samples;
    samples.reserve(n);

    const double amp = 0.6;
    const double twoPi = 6.283185307179586;
    for (size_t i = 0; i < n; ++i) {
        double t = static_cast<double>(i) / sampleRate;
        double x = amp * std::sin(twoPi * freqHz * t);
        int32_t v = static_cast<int32_t>(std::lround(x * 32767.0));
        v = std::clamp<int32_t>(v, -32768, 32767);
        samples.push_back(static_cast<int16_t>(v));
    }
    return samples;
}

// CLI
static void usage(const char* exe) {
    std::cout <<
        "Usage:\n"
        "  " << exe << " lpc_delta\n"
        "  " << exe << " lpc_avg4\n"
        "  " << exe << " subband\n"
        "  " << exe << " sine_wav <out.wav> [freqHz=440] [sampleRate=44100] [seconds=2]\n\n"
        "The first three modes run a built-in integer test vector and print results.\n"
        "The sine_wav mode generates a WAV file you can play in any audio player.\n";
}

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            usage(argv[0]);
            return 1;
        }
        const std::string mode = argv[1];

        const std::vector<int> S = {100, 103, 102, 101, 104, 108, 107, 110, 112, 111, 113};

        if (mode == "lpc_delta") {
            print_vec("S", S);
            auto D = lpc_delta_encode(S);
            print_vec("D", D);
            auto S2 = lpc_delta_decode(D);
            print_vec("S_decoded", S2);
            std::cout << ((S2 == S) ? "OK: decoded equals original\n" : "ERROR: mismatch\n");
            return 0;
        }

        if (mode == "lpc_avg4") {
            print_vec("S", S);
            auto code = lpc_avg4_encode(S);
            print_vec("Code", code);
            auto S2 = lpc_avg4_decode(code);
            print_vec("S_decoded", S2);
            std::cout << ((S2 == S) ? "OK: decoded equals original\n" : "ERROR: mismatch\n");
            return 0;
        }

        if (mode == "subband") {
            print_vec("S", S);
            auto sb = sc_sumdiff_encode(S);
            print_vec("Sum", sb.sum);
            print_vec("Diff", sb.diff);
            if (sb.last) std::cout << "Last = " << *sb.last << "\n";
            auto S2 = sc_sumdiff_decode(sb);
            print_vec("S_decoded", S2);
            std::cout << ((S2 == S) ? "OK: decoded equals original\n" : "ERROR: mismatch\n");
            return 0;
        }

        if (mode == "sine_wav") {
            if (argc < 3) {
                usage(argv[0]);
                return 1;
            }
            const std::string outPath = argv[2];
            const double freq = (argc >= 4) ? std::stod(argv[3]) : 440.0;
            const uint32_t sr = (argc >= 5) ? static_cast<uint32_t>(std::stoul(argv[4])) : 44100u;
            const double sec = (argc >= 6) ? std::stod(argv[5]) : 2.0;

            auto samples = generate_sine(freq, sec, sr);
            write_wav_pcm16_mono(outPath, samples, sr);
            std::cout << "WAV written: " << outPath << "\n";
            return 0;
        }

        usage(argv[0]);
        return 1;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 2;
    }
}
