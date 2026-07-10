/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1550
 * Dataset record id: teacher::codenet_3768809d25d41d56_simple_seed::grounded_direct_v1
 * sample_id: codenet_3768809d25d41d56_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: mat2d_int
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
int count_open_cells(const char *S, int H, int W) {
    int idx = 0;
    int ans = 0;
    int total = H * W;
    while (idx < total) {
        if (S[idx] == '.') {
            ans++;
        }
        idx++;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_open_cells(const char *S, int H, int W)
{
    int total = H * W;
    if (total <= 0) {
        return 0;
    }

    const uint8_t *p = (const uint8_t *)S;
    size_t remaining = (size_t)total;
    size_t idx = 0;

    size_t vlmax = __riscv_vsetvl_e32m4((size_t)-1);
    vuint32m4_t vacc = __riscv_vmv_v_x_u32m4(0, vlmax);

    while (remaining) {
        size_t vl = __riscv_vsetvl_e8m1(remaining);
        vuint8m1_t v = __riscv_vle8_v_u8m1(p + idx, vl);
        vbool8_t m = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'.', vl);
        vacc = __riscv_vadd_vx_u32m4_m(m, vacc, 1, vl);
        idx += vl;
        remaining -= vl;
    }

    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, 1);
    vuint32m1_t vsum = __riscv_vredsum_vs_u32m4_u32m1(vacc, vzero, vlmax);
    uint32_t ans = __riscv_vmv_x_s_u32m1_u32(vsum);

    return (int)ans;
}
