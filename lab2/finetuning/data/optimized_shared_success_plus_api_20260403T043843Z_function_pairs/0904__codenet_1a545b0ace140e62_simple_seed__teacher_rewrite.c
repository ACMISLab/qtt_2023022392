/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0904
 * Dataset record id: teacher::codenet_1a545b0ace140e62_simple_seed::grounded_direct_v1
 * sample_id: codenet_1a545b0ace140e62_simple_seed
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
char *reverse_string(const char *restrict str, char *restrict res, int n) {
    for (int i = 0; i < n; ++i) {
        res[i] = str[n - 1 - i];
    }
    res[n] = '\0';
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char * reverse_string(const char *restrict str, char *restrict res, int n)
{
    if (n <= 0) {
        res[0] = '\0';
        return res;
    }

    size_t di = 0;
    size_t nbytes = (size_t)n;

    while (di < nbytes) {
        size_t vl = __riscv_vsetvl_e8m1(nbytes - di);
        const int8_t *src = (const int8_t *)(str + (nbytes - di - vl));
        vint8m1_t vin = __riscv_vle8_v_i8m1(src, vl);

        vuint16m2_t vid = __riscv_vid_v_u16m2(vl);
        vuint16m2_t vmax = __riscv_vmv_v_x_u16m2((uint16_t)(vl - 1u), vl);
        vuint16m2_t vridx = __riscv_vsub_vv_u16m2(vmax, vid, vl);

        vint8m1_t vout = __riscv_vrgatherei16_vv_i8m1(vin, vridx, vl);
        __riscv_vse8_v_i8m1((int8_t *)(res + di), vout, vl);

        di += vl;
    }

    res[n] = '\0';
    return res;
}
