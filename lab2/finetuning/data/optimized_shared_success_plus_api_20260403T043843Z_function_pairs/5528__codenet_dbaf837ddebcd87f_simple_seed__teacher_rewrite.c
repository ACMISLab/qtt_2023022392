/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5528
 * Dataset record id: teacher::codenet_dbaf837ddebcd87f_simple_seed::grounded_direct_v1
 * sample_id: codenet_dbaf837ddebcd87f_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int extract_digits(long long in, int *digits) {
    long long in2 = in < 0 ? -in : in;
    int count = 0;
    while (in2 > 0) {
        digits[count] = (int)(in2 % 10);
        in2 /= 10;
        count++;
    }
    if (count == 0) {
        digits[0] = 0;
        count = 1;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int extract_digits(long long in, int *digits)
{
    long long in2 = in < 0 ? -in : in;
    int count = 0;

    if (in2 == 0) {
        digits[0] = 0;
        return 1;
    }

    size_t vl = __riscv_vsetvl_e32m1((size_t)4);
    uint32_t base = 1u;
    for (size_t j = 0; j < vl; ++j) {
        base *= 10u;
    }

    const uint32_t divs_full[4] = {1u, 10u, 100u, 1000u};
    vuint32m1_t vdiv = __riscv_vle32_v_u32m1(divs_full, vl);

    while (in2 > 0) {
        long long q = in2 / (long long)base;
        uint32_t r = (uint32_t)(in2 - q * (long long)base);

        vuint32m1_t vr = __riscv_vmv_v_x_u32m1(r, vl);
        vuint32m1_t vqv = __riscv_vdivu_vv_u32m1(vr, vdiv, vl);
        vuint32m1_t vdig = __riscv_vremu_vx_u32m1(vqv, 10u, vl);

        if (q != 0) {
            __riscv_vse32_v_u32m1((uint32_t *)(digits + count), vdig, vl);
            count += (int)vl;
        } else {
            size_t k = 1;
            if (vl >= 4 && r >= 1000u) {
                k = 4;
            } else if (vl >= 3 && r >= 100u) {
                k = 3;
            } else if (vl >= 2 && r >= 10u) {
                k = 2;
            }

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)k, vl);
            __riscv_vse32_v_u32m1_m(m, (uint32_t *)(digits + count), vdig, vl);
            count += (int)k;
        }

        in2 = q;
    }

    return count;
}
