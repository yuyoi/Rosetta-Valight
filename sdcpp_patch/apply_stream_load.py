"""Load big tensors in pieces in stable-diffusion.cpp, so loading needs less system RAM.

sd.cpp's loader reads a whole tensor into a per-thread buffer and then uploads it; the buffer keeps the size of the
largest tensor until loading ends. A model with one big table (HiDream-O1's 1.2 GB token embedding) holds that much RAM
for the whole load. With this patch a tensor that goes to a GPU unchanged (same type, plain file or mmap) is read and
uploaded in pieces of SD_LOAD_CHUNK_MB (default 64; 0 turns it off). GPU-independent. Together with Valight's staging
cap (GGML_VK_VALIGHT_STAGING_MB) HiDream's loading peak on an RX 470 host went from 2.7 GB of RAM to under 0.5 GB.

usage: python3 apply_stream_load.py <stable-diffusion.cpp dir>   (tested at commit 532d2c1, 2026-11-15)"""
import sys

path = sys.argv[1] + "/src/model_loader.cpp"
s = open(path, encoding="utf-8").read()
if "SD_LOAD_CHUNK_MB" in s:
    sys.exit("already patched")
anchor = """                    char* read_buf    = nullptr;
                    char* target_buf  = nullptr;
                    char* convert_buf = nullptr;
"""
assert s.count(anchor) == 1, ("anchor count", s.count(anchor))
for need in ["backend_tensor_set_mutex", "copy_to_backend_time_ms", "read_time_ms", "mmapped->copy_data(buf, n, tensor_storage.offset)",
             "file.seekg(tensor_storage.offset);", "size_t nbytes_to_read = tensor_storage.nbytes_to_read();"]:
    assert need in s, ("this sd.cpp version looks different, missing", need)
patch = """                    // Valight RAM diet: a big tensor that goes to a GPU unchanged is read and uploaded in pieces, so this
                    // thread's buffer never grows to the tensor's size. SD_LOAD_CHUNK_MB (default 64), 0 = off.
                    {
                        static const size_t stream_chunk = [] {
                            const char* e = getenv("SD_LOAD_CHUNK_MB");
                            return (size_t)(e && *e ? std::max(0, atoi(e)) : 64) << 20;
                        }();
                        if (stream_chunk != 0 && zip == nullptr && nbytes_to_read > stream_chunk &&
                            dst_tensor->buffer != nullptr && !ggml_backend_buffer_is_host(dst_tensor->buffer) &&
                            tensor_storage.type == dst_tensor->type && tensor_storage.nbytes() == nbytes_to_read &&
                            ggml_nbytes(dst_tensor) == nbytes_to_read) {
                            read_buffer.resize(stream_chunk);
                            bool ok = true;
                            for (size_t done = 0; done < nbytes_to_read && ok; done += stream_chunk) {
                                const size_t n = std::min(stream_chunk, nbytes_to_read - done);
                                t0 = ggml_time_ms();
                                if (mmapped) {
                                    ok = mmapped->copy_data((char*)read_buffer.data(), n, tensor_storage.offset + done);
                                } else {
                                    file.seekg(tensor_storage.offset + done);
                                    file.read((char*)read_buffer.data(), n);
                                    ok = (bool)file;
                                }
                                t1 = ggml_time_ms();
                                read_time_ms.fetch_add(t1 - t0);
                                if (!ok) {
                                    break;
                                }
                                t0 = ggml_time_ms();
                                {
                                    std::lock_guard<std::mutex> lock(backend_tensor_set_mutex);
                                    ggml_backend_tensor_set(dst_tensor, read_buffer.data(), done, n);
                                }
                                t1 = ggml_time_ms();
                                copy_to_backend_time_ms.fetch_add(t1 - t0);
                            }
                            if (!ok) {
                                LOG_ERROR("read tensor data failed: '%s'", file_path.c_str());
                                failed = true;
                                break;
                            }
                            bytes_processed.fetch_add((uint64_t)nbytes_to_read);
                            continue;
                        }
                    }

"""
s = s.replace(anchor, patch + anchor)
open(path, "w", encoding="utf-8", newline="\n").write(s)
print("patched", path)
