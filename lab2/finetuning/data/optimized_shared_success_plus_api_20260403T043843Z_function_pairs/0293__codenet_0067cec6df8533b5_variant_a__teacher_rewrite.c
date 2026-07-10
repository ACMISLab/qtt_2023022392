/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0293
 * Dataset record id: teacher::codenet_0067cec6df8533b5_variant_a::grounded_direct_v1
 * sample_id: codenet_0067cec6df8533b5_variant_a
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
int sieve_stride_conditional_reduce(const int *input, int length, int stride, unsigned char *vis, int vis_len, long long *sum_out)
{
    if (!input || !vis || !sum_out || length <= 0 || stride <= 0 || vis_len <= 2) {
        return -1;
    }

    for (int i = 0; i < vis_len; ++i) {
        vis[i] = 0;
    }
    vis[0] = 1;
    vis[1] = 1;

    for (int i = 2; (long long)i * (long long)i < (long long)vis_len; ++i) {
        if (vis[i] == 0) {
            for (long long j = (long long)i * (long long)i; j < (long long)vis_len; j += i) {
                vis[(int)j] = 1;
            }
        }
    }

    long long sum = 0;
    int kept = 0;
    for (int idx = 0; idx < length; idx += stride) {
        int v = *(input + idx);
        if (v >= 2 && v < vis_len && vis[v] == 0) {
            sum += (long long)v * (idx + 1);
            ++kept;
        } else if ((idx & 1) == 0 && v > 0) {
            sum -= v;
        }
    }

    *sum_out = sum;
    return kept;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_stride_conditional_reduce(const int *input, int length, int stride, unsigned char *vis, int vis_len, long long *sum_out)
{
    if (!input || !vis || !sum_out || length <= 0 || stride <= 0 || vis_len <= 2) {
        return -1;
    }

    for (int i = 0; i < vis_len; ++i) {
        vis[i] = 0;
    }
    vis[0] = 1;
    vis[1] = 1;

    for (int i = 2; (long long)i * (long long)i < (long long)vis_len; ++i) {
        if (vis[i] == 0) {
            for (long long j = (long long)i * (long long)i; j < (long long)vis_len; j += i) {
                vis[(int)j] = 1;
            }
        }
    }

    long long sum = 0;
    int kept = 0;
    int64_t contrib_buf[256];
    const ptrdiff_t elem_stride = (ptrdiff_t)sizeof(int64_t);

    int idx = 0;
    while (idx < length) {
        int chunk = 0;
        int cur_idx = idx;

        while (chunk < 256 && cur_idx < length) {
            int v = *(input + cur_idx);
            int64_t term = 0;

            if (v >= 2 && v < vis_len && vis[v] == 0) {
                term = (int64_t)v * (int64_t)(cur_idx + 1);
                ++kept;
            } else if ((cur_idx & 1) == 0 && v > 0) {
                term = -(int64_t)v;
            }

            contrib_buf[chunk] = term;
            ++chunk;
            cur_idx += stride;
        }

        int off = 0;
        while (off < chunk) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(chunk - off));
            vint64m1_t vterm = __riscv_vlse64_v_i64m1(&contrib_buf[off], elem_stride, vl);
            vint64m1_t vacc0 = __riscv_vmv_v_x_i64m1(0, vl);
            vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vterm, vacc0, vl);
            int64_t partial = 0;
            __riscv_vse64_v_i64m1(&partial, vred, 1);
            sum += (long long)partial;
            off += (int)vl;
        }

        idx = cur_idx;
    }

    *sum_out = sum;
    return kept;
}
