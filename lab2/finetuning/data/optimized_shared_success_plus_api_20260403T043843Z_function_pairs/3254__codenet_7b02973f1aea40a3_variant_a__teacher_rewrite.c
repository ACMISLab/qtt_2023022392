/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3254
 * Dataset record id: teacher::codenet_7b02973f1aea40a3_variant_a::grounded_direct_v1
 * sample_id: codenet_7b02973f1aea40a3_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
 * profile_bucket: vec1d_fp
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
double merge_sparse_signatures(const int *a_key, const double *a_val, int a_len,
                               const int *b_key, const double *b_val, int b_len,
                               double scale, double min_term) {
    double ret = 1.0;
    int i, j;

    for (i = 0; i < a_len; ++i) {
        int key = *(a_key + i);
        double va = *(a_val + i);
        int match = -1;
        double term;

        for (j = 0; j < b_len; ++j) {
            if (*(b_key + j) == key) {
                match = j;
                break;
            }
        }

        if (match >= 0) {
            term = 1.0 + scale * va * (*(b_val + match));
        } else {
            term = 1.0 + scale * va;
        }

        if (term < min_term) {
            term = min_term;
        }
        ret *= term;
    }

    for (j = 0; j < b_len; ++j) {
        int key = *(b_key + j);
        int exists_in_a = 0;
        double term;

        for (i = 0; i < a_len; ++i) {
            if (*(a_key + i) == key) {
                exists_in_a = 1;
                break;
            }
        }

        if (exists_in_a) {
            continue;
        }

        term = 1.0 + scale * (*(b_val + j));
        if (term < min_term) {
            term = min_term;
        }
        ret *= term;
    }

    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double merge_sparse_signatures(const int *a_key, const double *a_val, int a_len, const int *b_key, const double *b_val, int b_len, double scale, double min_term)
{
    double ret = 1.0;
    int a_n = a_len > 0 ? a_len : 0;
    int b_n = b_len > 0 ? b_len : 0;
    for (int i = 0; i < a_n; ++i) {
        const int key = a_key[i];
        const double va = a_val[i];
        int match = -1;

        int j = 0;
        while (j < b_n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(b_n - j));
            vint32m1_t vbk =
                __riscv_vle32_v_i32m1((const int32_t *)(b_key + j), vl);
            vbool32_t m =
                __riscv_vmseq_vx_i32m1_b32(vbk, (int32_t)key, vl);
            long pos = __riscv_vfirst_m_b32(m, vl);
            if (pos >= 0) {
                match = j + (int)pos;
                break;
            }
            j += (int)vl;
        }

        double term;
        if (match >= 0) {
            term = 1.0 + scale * va * b_val[match];
        } else {
            term = 1.0 + scale * va;
        }

        if (term < min_term) {
            term = min_term;
        }
        ret *= term;
    }

    for (int j = 0; j < b_n; ++j) {
        const int key = b_key[j];
        int exists_in_a = 0;

        int i = 0;
        while (i < a_n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(a_n - i));
            vint32m1_t vak =
                __riscv_vle32_v_i32m1((const int32_t *)(a_key + i), vl);
            vbool32_t m =
                __riscv_vmseq_vx_i32m1_b32(vak, (int32_t)key, vl);
            if (__riscv_vfirst_m_b32(m, vl) >= 0) {
                exists_in_a = 1;
                break;
            }
            i += (int)vl;
        }

        if (exists_in_a) {
            continue;
        }

        double term = 1.0 + scale * b_val[j];
        if (term < min_term) {
            term = min_term;
        }
        ret *= term;
    }

    return ret;
}
