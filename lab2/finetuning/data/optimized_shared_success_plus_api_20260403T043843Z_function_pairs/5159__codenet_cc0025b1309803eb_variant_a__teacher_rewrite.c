/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5159
 * Dataset record id: teacher::codenet_cc0025b1309803eb_variant_a::grounded_direct_v1
 * sample_id: codenet_cc0025b1309803eb_variant_a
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
int build_match_index_and_score(const int *a, unsigned int n, unsigned int a_stride,
                                const int *b, unsigned int m, unsigned int b_stride,
                                int *index_map, unsigned int map_stride) {
    int score = 0;
    for (unsigned int i = 0; i < n; ++i) {
        int value = a[i * a_stride];
        int found = -1;

        for (unsigned int j = 0; j < m; ++j) {
            if (value == b[j * b_stride]) {
                found = (int)j;
                if (i != j) {
                    score += 1;
                }
                break;
            }
        }

        index_map[i * map_stride] = found;
        if (found < 0 && (value & 1) == 0) {
            score += 2;
        }
    }
    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_match_index_and_score(const int *a, unsigned int n, unsigned int a_stride, const int *b, unsigned int m, unsigned int b_stride, int *index_map, unsigned int map_stride)
{
    int score = 0;
    ptrdiff_t b_byte_stride = (ptrdiff_t)b_stride * (ptrdiff_t)sizeof(int);

    for (unsigned int i = 0; i < n; ++i) {
        int value = a[i * a_stride];
        int found = -1;

        for (unsigned int j = 0; j < m;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(m - j));
            vint32m1_t vb = __riscv_vlse32_v_i32m1(b + j * b_stride, b_byte_stride, vl);
            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vb, value, vl);
            ptrdiff_t first = __riscv_vfirst_m_b32(meq, vl);
            if (first >= 0) {
                unsigned int match_j = j + (unsigned int)first;
                found = (int)match_j;
                if (i != match_j) {
                    score += 1;
                }
                break;
            }
            j += (unsigned int)vl;
        }

        index_map[i * map_stride] = found;
        if (found < 0 && (value & 1) == 0) {
            score += 2;
        }
    }

    return score;
}
