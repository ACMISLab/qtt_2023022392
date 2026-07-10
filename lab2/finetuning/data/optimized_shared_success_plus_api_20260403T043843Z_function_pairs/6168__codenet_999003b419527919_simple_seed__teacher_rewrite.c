/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6168
 * Dataset record id: teacher::codenet_999003b419527919_simple_seed::whitelist_strict_v1
 * sample_id: codenet_999003b419527919_simple_seed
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
int to_mcxi(int n, const char *letters, char *out) {
    int d = 0;
    int len = 0;
    while (n > 0) {
        int m = n % 10;
        n /= 10;
        if (m > 0) {
            out[len++] = letters[d];
            if (m != 1) {
                out[len++] = (char)('0' + m);
            }
        }
        d++;
    }

    int i = 0;
    int j = len - 1;
    while (i < j) {
        char t = out[i];
        out[i] = out[j];
        out[j] = t;
        i++;
        j--;
    }

    out[len] = '\0';
    return len;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int to_mcxi(int n, const char *letters, char *out)
{
    int d = 0;
    int len = 0;

    while (n > 0) {
        int m = n % 10;
        n /= 10;
        if (m > 0) {
            out[len++] = letters[d];
            if (m != 1) {
                out[len++] = (char)('0' + m);
            }
        }
        d++;
    }

    int i = 0;
    int j = len - 1;
    while (i < j) {
        size_t max_pairs = (size_t)((j - i + 1) >> 1);
        size_t vl = __riscv_vsetvl_e8m1(max_pairs);

        vuint8m1_t vid = __riscv_vid_v_u8m1(vl);
        vuint8m1_t vconst = __riscv_vmv_v_x_u8m1((uint8_t)(vl - 1), vl);
        vuint8m1_t ridx = __riscv_vsub_vv_u8m1(vconst, vid, vl);

        uint8_t *lptr = (uint8_t *)(out + i);
        uint8_t *rptr = (uint8_t *)(out + (j - (int)vl + 1));

        vuint8m1_t vlv = __riscv_vle8_v_u8m1(lptr, vl);
        vuint8m1_t vrv = __riscv_vle8_v_u8m1(rptr, vl);
        vuint8m1_t vlr = __riscv_vrgather_vv_u8m1(vlv, ridx, vl);
        vuint8m1_t vrr = __riscv_vrgather_vv_u8m1(vrv, ridx, vl);
        __riscv_vse8_v_u8m1(lptr, vrr, vl);
        __riscv_vse8_v_u8m1(rptr, vlr, vl);

        i += (int)vl;
        j -= (int)vl;
    }
    out[len] = '\0';
    return len;
}
