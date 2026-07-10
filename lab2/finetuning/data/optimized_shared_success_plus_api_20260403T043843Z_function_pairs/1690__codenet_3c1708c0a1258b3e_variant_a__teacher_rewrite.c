/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1690
 * Dataset record id: teacher::codenet_3c1708c0a1258b3e_variant_a::grounded_direct_v1
 * sample_id: codenet_3c1708c0a1258b3e_variant_a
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
void analyze_strided_matches(const int *a, const int *b, int n, int stride, int result[2]) {
    int exact = 0;
    int displaced = 0;

    if (!a || !b || !result || n <= 0) {
        if (result) {
            result[0] = 0;
            result[1] = 0;
        }
        return;
    }

    if (stride <= 0) {
        stride = 1;
    }

    for (int lane = 0; lane < stride && lane < n; ++lane) {
        for (int i = lane; i < n; i += stride) {
            int value = b[i];
            if (a[i] == value) {
                exact++;
            } else {
                int found = 0;
                for (int j = lane; j < n; j += stride) {
                    if (j != i && a[j] == value) {
                        found = 1;
                        break;
                    }
                }
                displaced += found;
            }
        }
    }

    result[0] = exact;
    result[1] = displaced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void analyze_strided_matches(const int *a, const int *b, int n, int stride, int result[2])
{
    int exact = 0;
    int displaced = 0;

    if (!a || !b || !result || n <= 0) {
        if (result) {
            result[0] = 0;
            result[1] = 0;
        }
        return;
    }

    if (stride <= 0) {
        stride = 1;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int lane = 0; lane < stride && lane < n; ++lane) {
        int count = ((n - 1 - lane) / stride) + 1;
        const int *a_lane = a + lane;
        const int *b_lane = b + lane;

        for (int pos = 0; pos < count; ++pos) {
            int ai = a_lane[pos * stride];
            int value = b_lane[pos * stride];

            if (ai == value) {
                exact++;
                continue;
            }

            int found = 0;
            int jpos = 0;
            while (jpos < count) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(count - jpos));
                const int *a_base = a_lane + jpos * stride;
                vint32m1_t va = __riscv_vlse32_v_i32m1((const int32_t *)a_base, byte_stride, vl);
                vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(va, value, vl);
                if (__riscv_vfirst_m_b32(meq, vl) >= 0) {
                    found = 1;
                    break;
                }
                jpos += (int)vl;
            }
            displaced += found;
        }
    }

    result[0] = exact;
    result[1] = displaced;
}
