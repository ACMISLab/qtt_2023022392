/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5447
 * Dataset record id: teacher::codenet_d8c33d4ffed63fb5_simple_seed::grounded_direct_v1
 * sample_id: codenet_d8c33d4ffed63fb5_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int search(const int *restrict a, int N, int *restrict s) {
    int found = 0;
    int first_i = -1;
    int first_gap = 0;

    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            int eq = (a[i] == a[j]);
            int take = (!found) & eq;
            first_i = take ? i : first_i;
            first_gap = take ? (j - i) : first_gap;
            found |= eq;
        }
    }

    if (found) {
        *s = first_gap;
    }
    return first_i;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int search(const int *restrict a, int N, int *restrict s)
{
    int found = 0;
    int first_i = -1;
    int first_gap = 0;

    if (N <= 1) {
        return -1;
    }

    for (int i = 0; i < N && !found; ++i) {
        const int ai = a[i];
        int j = i + 1;

        while (j < N && !found) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)(N - j));
            vint32m1_t vj = __riscv_vle32_v_i32m1((const int32_t *)(a + j), vl);
            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vj, ai, vl);
            long pos = __riscv_vfirst_m_b32(meq, vl);
            if (pos >= 0) {
                found = 1;
                first_i = i;
                first_gap = (j + (int)pos) - i;
                break;
            }
            j += (int)vl;
        }
    }

    if (found) {
        *s = first_gap;
    }
    return first_i;
}
