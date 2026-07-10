/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0346
 * Dataset record id: teacher::codenet_04787011f35256d6_variant_a::grounded_direct_v1
 * sample_id: codenet_04787011f35256d6_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_int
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
int collect_active_indices_stride(const unsigned char *visited,
                                  const int *values,
                                  int n,
                                  int stride,
                                  int *active_idx,
                                  int *active_prefix,
                                  long long *total)
{
    if (total) {
        *total = 0;
    }
    if (visited == 0 || active_idx == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    long long running = 0;
    int out_count = 0;

    for (int i = 0; i < n; i += stride) {
        if (visited[i] == 0) {
            int cur = values ? values[i] : (i + 1);

            if (i >= stride && visited[i - stride] == 0) {
                int prev = values ? values[i - stride] : (i - stride + 1);
                if (cur > prev) {
                    cur -= (cur - prev) / 2;
                }
            }

            running += cur;
            active_idx[out_count] = i;
            if (active_prefix) {
                active_prefix[out_count] = (int)running;
            }
            out_count++;
        } else {
            running -= (i & 1);
        }
    }

    if (active_prefix) {
        for (int k = 1; k < out_count; ++k) {
            if (active_prefix[k] < active_prefix[k - 1]) {
                active_prefix[k] = active_prefix[k - 1];
            }
        }
    }

    if (total) {
        *total = running;
    }
    return out_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_active_indices_stride(const unsigned char *visited, const int *values, int n, int stride, int *active_idx, int *active_prefix, long long *total)
{
    if (total) {
        *total = 0;
    }
    if (visited == 0 || active_idx == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    long long running = 0;
    int out_count = 0;

    int64_t delta_block[256];
    int delta_len = 0;
    vint64m1_t vtotal = __riscv_vmv_v_x_i64m1(0, 1);

    for (int i = 0; i < n; i += stride) {
        long long delta;
        if (visited[i] == 0) {
            int cur = values ? values[i] : (i + 1);

            if (i >= stride && visited[i - stride] == 0) {
                int prev = values ? values[i - stride] : (i - stride + 1);
                if (cur > prev) {
                    cur -= (cur - prev) / 2;
                }
            }

            running += (long long)cur;
            delta = (long long)cur;
            active_idx[out_count] = i;
            if (active_prefix) {
                active_prefix[out_count] = (int)running;
            }
            out_count++;
        } else {
            long long dec = (long long)(i & 1);
            running -= dec;
            delta = -dec;
        }

        delta_block[delta_len++] = (int64_t)delta;
        if (delta_len == 256) {
            int consumed = 0;
            while (consumed < delta_len) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(delta_len - consumed));
                vint64m1_t vdelta = __riscv_vle64_v_i64m1(delta_block + consumed, vl);
                vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);
                vint64m1_t vsum = __riscv_vredsum_vs_i64m1_i64m1(vdelta, vzero, vl);
                vtotal = __riscv_vadd_vv_i64m1(vtotal, vsum, 1);
                consumed += (int)vl;
            }
            delta_len = 0;
        }
    }

    if (delta_len > 0) {
        int consumed = 0;
        while (consumed < delta_len) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(delta_len - consumed));
            vint64m1_t vdelta = __riscv_vle64_v_i64m1(delta_block + consumed, vl);
            vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);
            vint64m1_t vsum = __riscv_vredsum_vs_i64m1_i64m1(vdelta, vzero, vl);
            vtotal = __riscv_vadd_vv_i64m1(vtotal, vsum, 1);
            consumed += (int)vl;
        }
    }

    if (active_prefix) {
        for (int k = 1; k < out_count; ++k) {
            if (active_prefix[k] < active_prefix[k - 1]) {
                active_prefix[k] = active_prefix[k - 1];
            }
        }
    }

    running = (long long)__riscv_vmv_x_s_i64m1_i64(vtotal);

    if (total) {
        *total = running;
    }
    return out_count;
}
