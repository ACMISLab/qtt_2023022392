/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2387
 * Dataset record id: teacher::codenet_568fa5f5a8828050_variant_a::grounded_direct_v1
 * sample_id: codenet_568fa5f5a8828050_variant_a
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
int choose_best_strided_key(const int *src, int src_len, const int *keys, int key_len, int stride, int *scores)
{
    int i, j;
    int step;

    if (src == 0 || keys == 0 || scores == 0 || src_len <= 0 || key_len <= 0) {
        return -1;
    }

    step = (stride > 0) ? stride : 1;

    for (i = 0; i < key_len; ++i) {
        scores[i] = 0;
    }

    for (i = 0; i < key_len; ++i) {
        int key = keys[i];
        int start = i % step;
        const int *p = src + start;

        for (j = start; j < src_len; j += step, p += step) {
            int v = *p;
            if (v == key) {
                scores[i] += 3;
            } else if (v < key) {
                scores[i] += 1;
            }
        }
    }

    int best_idx = 0;
    int best_score = scores[0];

    for (i = 1; i < key_len; ++i) {
        if (scores[i] > best_score) {
            best_score = scores[i];
            best_idx = i;
        } else if (scores[i] == best_score && keys[i] < keys[best_idx]) {
            best_idx = i;
        }
    }

    return best_idx;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int choose_best_strided_key(const int *src, int src_len, const int *keys,
                           int key_len, int stride, int *scores)
{
    if (src == 0 || keys == 0 || scores == 0 || src_len <= 0 || key_len <= 0) {
        return -1;
    }

    int step = (stride > 0) ? stride : 1;

    for (int i = 0; i < key_len; ++i) {
        scores[i] = 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int32_t);

    for (int i = 0; i < key_len; ++i) {
        int key = keys[i];
        int start = i % step;

        if (start >= src_len) {
            scores[i] = 0;
            continue;
        }

        int count = 1 + (src_len - 1 - start) / step;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        int done = 0;
        while (done < count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - done));
            const int32_t *base = (const int32_t *)(src + start + done * step);

            vint32m1_t vs = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vs, key, vl);
            vbool32_t mlt = __riscv_vmslt_vx_i32m1_b32(vs, key, vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t veq = __riscv_vmerge_vxm_i32m1(vzero, 3, meq, vl);
            vint32m1_t vlt = __riscv_vmerge_vxm_i32m1(vzero, 1, mlt, vl);
            vint32m1_t vinc = __riscv_vadd_vv_i32m1(veq, vlt, vl);

            vacc = __riscv_vadd_vv_i32m1(vacc, vinc, vl);
            done += (int)vl;
        }

        vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vinit, vlmax);
        scores[i] = (int)__riscv_vmv_x_s_i32m1_i32(vsum);
    }

    int best_idx = 0;
    int best_score = scores[0];

    for (int i = 1; i < key_len; ++i) {
        if (scores[i] > best_score) {
            best_score = scores[i];
            best_idx = i;
        } else if (scores[i] == best_score && keys[i] < keys[best_idx]) {
            best_idx = i;
        }
    }

    return best_idx;
}
