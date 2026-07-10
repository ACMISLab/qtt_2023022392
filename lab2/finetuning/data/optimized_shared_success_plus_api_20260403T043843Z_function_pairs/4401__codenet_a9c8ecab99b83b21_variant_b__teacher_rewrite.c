/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4401
 * Dataset record id: teacher::codenet_a9c8ecab99b83b21_variant_b::grounded_direct_v1
 * sample_id: codenet_a9c8ecab99b83b21_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_int
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
int accumulate_manhattan_layers(const int *input, int rows, int cols, int max_layer, int *layer_sum, int *layer_map) {
    if (input == 0 || layer_sum == 0 || layer_map == 0 || rows <= 0 || cols <= 0 || max_layer < 0) {
        return 0;
    }

    int layer_idx = 0;
    while (layer_idx <= max_layer) {
        layer_sum[layer_idx] = 0;
        layer_idx++;
    }

    int total = rows * cols;
    int idx = 0;
    while (idx < total) {
        layer_map[idx] = (input[idx] > 0) ? 0 : -1;
        idx++;
    }

    int current = 0;
    do {
        idx = 0;
        while (idx < total) {
            if (layer_map[idx] == current) {
                int r = idx / cols;
                int c = idx - r * cols;
                int next = current + 1;

                if (next <= max_layer) {
                    if (r > 0) {
                        int up = idx - cols;
                        if (layer_map[up] == -1) {
                            layer_map[up] = next;
                        }
                    }
                    if (r + 1 < rows) {
                        int down = idx + cols;
                        if (layer_map[down] == -1) {
                            layer_map[down] = next;
                        }
                    }
                    if (c > 0) {
                        int left = idx - 1;
                        if (layer_map[left] == -1) {
                            layer_map[left] = next;
                        }
                    }
                    if (c + 1 < cols) {
                        int right = idx + 1;
                        if (layer_map[right] == -1) {
                            layer_map[right] = next;
                        }
                    }
                }
            }
            idx++;
        }

        current++;
        while (current <= max_layer) {
            int found = 0;
            int probe = 0;
            while (probe < total) {
                if (layer_map[probe] == current) {
                    found = 1;
                    break;
                }
                probe++;
            }
            if (found) {
                break;
            }
            current++;
        }
    } while (current <= max_layer);

    idx = 0;
    while (idx < total) {
        int layer = layer_map[idx];
        if (layer >= 0 && layer <= max_layer) {
            layer_sum[layer] += input[idx];
        }
        idx++;
    }

    int highest = -1;
    idx = 0;
    while (idx < total) {
        if (layer_map[idx] > highest) {
            highest = layer_map[idx];
        }
        idx++;
    }

    if (highest > max_layer) {
        highest = max_layer;
    }
    return highest + 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_manhattan_layers(const int *input, int rows, int cols, int max_layer, int *layer_sum, int *layer_map)
{
    if (input == 0 || layer_sum == 0 || layer_map == 0 || rows <= 0 || cols <= 0 || max_layer < 0) {
        return 0;
    }

    {
        int remaining = max_layer + 1;
        int offset = 0;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(layer_sum + offset), vz, vl);
            offset += (int)vl;
            remaining -= (int)vl;
        }
    }

    int total = rows * cols;

    {
        int idx = 0;
        while (idx < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
            vint32m1_t vin = __riscv_vle32_v_i32m1((const int32_t *)(input + idx), vl);
            vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(vin, 0, vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
            vint32m1_t vmap = __riscv_vmerge_vvm_i32m1(vneg1, vzero, m_pos, vl);
            __riscv_vse32_v_i32m1((int32_t *)(layer_map + idx), vmap, vl);
            idx += (int)vl;
        }
    }

    int current = 0;
    do {
        int idx = 0;
        while (idx < total) {
            if (layer_map[idx] == current) {
                int r = idx / cols;
                int c = idx - r * cols;
                int next = current + 1;

                if (next <= max_layer) {
                    if (r > 0) {
                        int up = idx - cols;
                        if (layer_map[up] == -1) {
                            layer_map[up] = next;
                        }
                    }
                    if (r + 1 < rows) {
                        int down = idx + cols;
                        if (layer_map[down] == -1) {
                            layer_map[down] = next;
                        }
                    }
                    if (c > 0) {
                        int left = idx - 1;
                        if (layer_map[left] == -1) {
                            layer_map[left] = next;
                        }
                    }
                    if (c + 1 < cols) {
                        int right = idx + 1;
                        if (layer_map[right] == -1) {
                            layer_map[right] = next;
                        }
                    }
                }
            }
            idx++;
        }

        current++;
        while (current <= max_layer) {
            int found = 0;
            int probe = 0;
            while (probe < total) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(total - probe));
                vint32m1_t vmap = __riscv_vle32_v_i32m1((const int32_t *)(layer_map + probe), vl);
                vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vmap, current, vl);
                if (__riscv_vcpop_m_b32(meq, vl) != 0) {
                    found = 1;
                    break;
                }
                probe += (int)vl;
            }
            if (found) {
                break;
            }
            current++;
        }
    } while (current <= max_layer);

    {
        int idx = 0;
        while (idx < total) {
            int layer = layer_map[idx];
            if (layer >= 0 && layer <= max_layer) {
                layer_sum[layer] += input[idx];
            }
            idx++;
        }
    }

    int highest = -1;
    if (total > 0) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)total);
        vint32m1_t vmax = __riscv_vmv_v_x_i32m1(-1, vlmax);
        int idx = 0;
        while (idx < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(layer_map + idx), vl);
            vmax = __riscv_vmax_vv_i32m1(vmax, v, vl);
            idx += (int)vl;
        }
        highest = __riscv_vmv_x_s_i32m1_i32(__riscv_vredmax_vs_i32m1_i32m1(vmax, __riscv_vmv_v_x_i32m1(-1, vlmax), vlmax));
    }

    if (highest > max_layer) {
        highest = max_layer;
    }
    return highest + 1;
}
