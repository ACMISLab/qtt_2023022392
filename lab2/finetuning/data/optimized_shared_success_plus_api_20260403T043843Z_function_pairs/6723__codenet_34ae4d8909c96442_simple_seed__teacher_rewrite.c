/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6723
 * Dataset record id: teacher::codenet_34ae4d8909c96442_simple_seed::grounded_direct_v1
 * sample_id: codenet_34ae4d8909c96442_simple_seed
 * split: val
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
int mcxi_to_int(const char *a, const char *mcxi) {
    int i, j, len = 0;
    int num = 0;
    int place = 1;

    while (a[len] != '\0') {
        ++len;
    }

    for (i = 0; i < 4; ++i) {
        for (j = 0; j < len; ++j) {
            if (mcxi[i] == a[j]) {
                if (j > 0 && a[j - 1] >= '0' && a[j - 1] <= '9') {
                    num += (a[j - 1] - '0') * place;
                } else {
                    num += place;
                }
                break;
            }
        }
        place *= 10;
    }

    return num;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mcxi_to_int(const char *a, const char *mcxi)
{
    int len = 0;
    const uint8_t *ua = (const uint8_t *)a;

    while (a[len] != '\0') {
        ++len;
    }

    int num = 0;
    int place = 1;

    for (int i = 0; i < 4; ++i) {
        uint8_t target = (uint8_t)mcxi[i];
        int pos = -1;

        for (int j = 0; j < len; ) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(len - j));
            vuint8m1_t va = __riscv_vle8_v_u8m1(ua + j, vl);
            vbool8_t m = __riscv_vmseq_vx_u8m1_b8(va, target, vl);
            long first = __riscv_vfirst_m_b8(m, vl);
            if (first >= 0) {
                pos = j + (int)first;
                break;
            }
            j += (int)vl;
        }

        if (pos >= 0) {
            int coeff = 1;
            if (pos > 0) {
                uint8_t p = ua[pos - 1];
                if ((unsigned)(p - (uint8_t)'0') <= 9u) {
                    coeff = (int)(p - (uint8_t)'0');
                }
            }
            num += coeff * place;
        }
        place *= 10;
    }

    return num;
}
