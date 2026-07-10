/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4460
 * Dataset record id: teacher::codenet_ac0df3d36a54b981_variant_a::grounded_direct_v1
 * sample_id: codenet_ac0df3d36a54b981_variant_a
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
int score_strided_overlap(const int *a, const int *b, int n, int stride, int *exact, int *misplaced)
{
    if (a == 0 || b == 0 || exact == 0 || misplaced == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    int exact_local = 0;
    int misplaced_local = 0;
    int penalty = 0;

    for (int i = 0; i < n; ++i) {
        int ai = a[i * stride];
        int bi = b[i * stride];

        if (ai == bi) {
            exact_local++;
            continue;
        }

        int found_elsewhere = 0;
        for (int j = 0; j < n; ++j) {
            if (j == i) {
                continue;
            }
            if (ai == b[j * stride]) {
                misplaced_local++;
                found_elsewhere = 1;
                break;
            }
        }

        if (!found_elsewhere) {
            penalty += (ai > bi) ? (ai - bi) : (bi - ai);
        }
    }

    *exact = exact_local;
    *misplaced = misplaced_local;
    return exact_local * 3 + misplaced_local - penalty;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int score_strided_overlap(const int *a, const int *b, int n, int stride, int *exact, int *misplaced)
{
    if (a == 0 || b == 0 || exact == 0 || misplaced == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    int exact_local = 0;
    int misplaced_local = 0;
    int penalty = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);

    for (int i = 0; i < n; ++i) {
        int ai = a[i * stride];
        int bi = b[i * stride];

        if (ai == bi) {
            exact_local++;
            continue;
        }

        int j = 0;
        size_t vl = vlmax;
        vint32m1_t vb = __riscv_vlse32_v_i32m1(b, byte_stride, vl);
        vbool32_t m_any = __riscv_vmseq_vx_i32m1_b32(vb, ai, vl);
        j += (int)vl;

        while (j < n) {
            vl = __riscv_vsetvl_e32m1((size_t)(n - j));
            vb = __riscv_vlse32_v_i32m1(b + (ptrdiff_t)j * stride, byte_stride, vl);
            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vb, ai, vl);
            m_any = __riscv_vmor_mm_b32(m_any, m, vl);
            j += (int)vl;
        }

        int found_elsewhere = (__riscv_vcpop_m_b32(m_any, vlmax) != 0);
        if (found_elsewhere) {
            misplaced_local++;
        } else {
            penalty += (ai > bi) ? (ai - bi) : (bi - ai);
        }
    }

    *exact = exact_local;
    *misplaced = misplaced_local;
    return exact_local * 3 + misplaced_local - penalty;
}
