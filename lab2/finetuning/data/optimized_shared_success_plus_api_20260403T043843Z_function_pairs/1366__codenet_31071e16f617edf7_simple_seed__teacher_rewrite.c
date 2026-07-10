/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1366
 * Dataset record id: teacher::codenet_31071e16f617edf7_simple_seed::grounded_direct_v1
 * sample_id: codenet_31071e16f617edf7_simple_seed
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
int compute(const int *in, int *out, int n, int y, int m, int d) {
    int sum = 1;
    int y3 = y % 3;
    int tail = (y3 == 0) ? (20 - d) : ((m % 2) ? (20 - d) : (19 - d));
    for (int i = 0; i < n; ++i) {
        int v = in[i] + (((y + 1 + i) % 3 == 0) ? 200 : 195) + ((y3 == 0) ? 20 : (((m + 1 + i) % 2) ? 20 : 19)) + tail;
        out[i] = v;
        sum += v;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute(const int *in, int *out, int n, int y, int m, int d)
{
    if (n <= 0) {
        return 1;
    }

    int sum = 1;
    int y3 = y % 3;
    int tail = (y3 == 0) ? (20 - d) : (((m % 2) != 0) ? (20 - d) : (19 - d));
    int base_const = 195 + ((y3 == 0) ? 20 : 19) + tail;

    int r3 = 0;
    for (int r = 0; r < 3; ++r) {
        if (((y + 1 + r) % 3) == 0) {
            r3 = r;
            break;
        }
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
    const uint32_t um = (uint32_t)(m + 1);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vindex = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);

        vuint32m1_t vmod3 = __riscv_vremu_vx_u32m1(vindex, 3u, vl);
        vbool32_t m5 = __riscv_vmseq_vx_u32m1_b32(vmod3, (uint32_t)r3, vl);

        vint32m1_t vin = __riscv_vle32_v_i32m1((const int32_t *)(in + i), vl);
        vint32m1_t vout = __riscv_vadd_vx_i32m1(vin, (int32_t)base_const, vl);
        vout = __riscv_vadd_vx_i32m1_m(m5, vout, 5, vl);

        if (y3 != 0) {
            vuint32m1_t vpar = __riscv_vand_vx_u32m1(__riscv_vadd_vx_u32m1(vindex, um, vl), 1u, vl);
            vbool32_t m1 = __riscv_vmsne_vx_u32m1_b32(vpar, 0u, vl);
            vout = __riscv_vadd_vx_i32m1_m(m1, vout, 1, vl);
        }

        __riscv_vse32_v_i32m1((int32_t *)(out + i), vout, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, vout, vl);

        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    sum += (int)__riscv_vmv_x_s_i32m1_i32(vred);
    return sum;
}
