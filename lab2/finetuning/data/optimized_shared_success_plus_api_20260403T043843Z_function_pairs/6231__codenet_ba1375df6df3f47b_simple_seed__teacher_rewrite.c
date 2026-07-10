/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6231
 * Dataset record id: teacher::codenet_ba1375df6df3f47b_simple_seed::whitelist_strict_v1
 * sample_id: codenet_ba1375df6df3f47b_simple_seed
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
char dominant_zero_count_from_first_byte(const unsigned char *bytes, short r) {
    short i;
    char sum = 0;
    unsigned char byte = bytes[0];

    for (i = 0; i < r; i++) {
        if (!((byte >> i) & 1u)) {
            sum += 1;
        }
    }

    if (sum < r - sum) sum = (char)(r - sum);
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char dominant_zero_count_from_first_byte(const unsigned char *bytes, short r)
{
    int rr = (int)r;
    if (rr <= 0) {
        return (char)0;
    }

    int rbits = rr < 8 ? rr : 8;
    size_t vl = __riscv_vsetvl_e8m1((size_t)rbits);

    vuint8m1_t vb = __riscv_vmv_v_x_u8m1(bytes[0], vl);
    vuint8m1_t vsh = __riscv_vsrl_vv_u8m1(vb, __riscv_vid_v_u8m1(vl), vl);
    vuint8m1_t vbit = __riscv_vand_vx_u8m1(vsh, 1, vl);
    vbool8_t mz = __riscv_vmseq_vx_u8m1_b8(vbit, 0, vl);

    vuint8m1_t inc8 = __riscv_vmerge_vxm_u8m1(__riscv_vmv_v_x_u8m1(0, vl), 1, mz, vl);
    vuint32m4_t vacc = __riscv_vmv_v_x_u32m4(0, vl);
    vacc = __riscv_vadd_vv_u32m4(vacc, __riscv_vzext_vf4_u32m4(inc8, vl), vl);

    vuint32m1_t vzero32 = __riscv_vmv_v_x_u32m1(0, vl);
    vuint32m1_t vsum = __riscv_vredsum_vs_u32m4_u32m1(vacc, vzero32, vl);
    int sum = (int)__riscv_vmv_x_s_u32m1_u32(vsum);

    if (rr > 8) {
        sum += rr - 8;
    }

    if (sum < rr - sum) {
        sum = rr - sum;
    }
    return (char)sum;
}
