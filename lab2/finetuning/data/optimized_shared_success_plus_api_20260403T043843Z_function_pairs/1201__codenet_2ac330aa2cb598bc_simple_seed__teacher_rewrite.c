/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1201
 * Dataset record id: teacher::codenet_2ac330aa2cb598bc_simple_seed::grounded_direct_v1
 * sample_id: codenet_2ac330aa2cb598bc_simple_seed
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
int simple_seed_ixcm(int x, char *out) {
    int i, pos = 0;
    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;

    for (i = 0; i < 4; ++i) {
        int digit = x % 10;
        if (i == 0) d0 = digit;
        else if (i == 1) d1 = digit;
        else if (i == 2) d2 = digit;
        else d3 = digit;
        x /= 10;
    }

    for (i = 3; i >= 0; --i) {
        int cnt = (i == 0) ? d0 : (i == 1 ? d1 : (i == 2 ? d2 : d3));
        char c = "ixcm"[i];
        while (cnt > 0) {
            out[pos++] = c;
            --cnt;
        }
    }

    out[pos] = '\0';
    return pos;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_ixcm(int x, char *out)
{
    int i, pos = 0;
    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;

    for (i = 0; i < 4; ++i) {
        int digit = x % 10;
        if (i == 0) d0 = digit;
        else if (i == 1) d1 = digit;
        else if (i == 2) d2 = digit;
        else d3 = digit;
        x /= 10;
    }

    for (i = 3; i >= 0; --i) {
        int cnt = (i == 0) ? d0 : (i == 1 ? d1 : (i == 2 ? d2 : d3));
        unsigned char c = (unsigned char)"ixcm"[i];
        if (cnt <= 0) {
            continue;
        }

        while (cnt > 0) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)cnt);
            vuint8m1_t vc = __riscv_vmv_v_x_u8m1(c, vl);
            __riscv_vse8_v_u8m1((uint8_t *)(out + pos), vc, vl);
            pos += (int)vl;
            cnt -= (int)vl;
        }
    }

    out[pos] = '\0';
    return pos;
}
