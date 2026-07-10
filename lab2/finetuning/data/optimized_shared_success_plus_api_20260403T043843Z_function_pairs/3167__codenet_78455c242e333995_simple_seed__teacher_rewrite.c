/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3167
 * Dataset record id: teacher::codenet_78455c242e333995_simple_seed::grounded_direct_v1
 * sample_id: codenet_78455c242e333995_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void codenet_simple_seed_fp_v1(float *restrict a, int n, float *restrict out) {
    if (n <= 0) {
        out[0] = 0.0f;
        return;
    }
    if (n == 1) {
        out[0] = a[0];
        return;
    }

    for (int i = 1; i < n; ++i) {
        float key = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] > key) {
            a[j + 1] = a[j];
            --j;
        }
        a[j + 1] = key;
    }

    float ans = (a[0] + a[1]) * 0.5f;
    for (int i = 2; i < n; ++i) {
        ans = (ans + a[i]) * 0.5f;
    }
    out[0] = ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1(float *restrict a, int n, float *restrict out)
{
    if (n <= 0) {
        out[0] = 0.0f;
        return;
    }
    if (n == 1) {
        out[0] = a[0];
        return;
    }

    for (int i = 1; i < n; ++i) {
        float key = a[i];
        int j = i - 1;
        while (j >= 0) {
            size_t remaining = (size_t)(j + 1);
            size_t vl = __riscv_vsetvl_e32m1(remaining);

            vfloat32m1_t v = __riscv_vlse32_v_f32m1(a + j, -(ptrdiff_t)sizeof(float), vl);
            vbool32_t m_gt = __riscv_vmfgt_vf_f32m1_b32(v, key, vl);
            vbool32_t m_stop = __riscv_vmnot_m_b32(m_gt, vl);

            long first = __riscv_vfirst_m_b32(m_stop, vl);
            if (first >= 0) {
                j -= (int)first;
                break;
            }
            j -= (int)vl;
        }
        int pos = j + 1;

        int k = i - 1;
        while (k >= pos) {
            size_t avl = (size_t)(k - pos + 1);
            size_t vl = __riscv_vsetvl_e32m1(avl);
            int ivl = (int)vl;
            vfloat32m1_t v = __riscv_vle32_v_f32m1(a + (k - ivl + 1), vl);
            __riscv_vse32_v_f32m1(a + (k - ivl + 2), v, vl);
            k -= ivl;
        }
        a[pos] = key;
    }

    float ans = (a[0] + a[1]) * 0.5f;
    for (int i = 2; i < n; ++i) {
        ans = (ans + a[i]) * 0.5f;
    }
    out[0] = ans;
}
