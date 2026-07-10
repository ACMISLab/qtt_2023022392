/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5858
 * Dataset record id: teacher::codenet_f67a76b39a58849d_simple_seed::grounded_direct_v1
 * sample_id: codenet_f67a76b39a58849d_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int solve(int r, int c, const int *field) {
    int res = 0;
    for (int i = 0; i < c; i++) {
        int cnt = 0;
        for (int j = 0; j < r; j++) {
            if (field[j * c + i] == 0) {
                cnt++;
            }
        }
        res += (cnt > (r - cnt)) ? cnt : (r - cnt);
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(int r, int c, const int *field)
{
    if (r <= 0 || c <= 0) return 0;

    const size_t cols = (size_t)c;
    const int32_t *base = (const int32_t *)field;

    size_t vlmax = __riscv_vsetvl_e32m4(cols);
    vuint32m4_t vid = __riscv_vid_v_u32m4(vlmax);
    vint32m4_t vsum = __riscv_vmv_v_x_i32m4(0, vlmax);

    for (size_t i = 0; i < cols; i += vlmax) {
        size_t remaining = cols - i;
        vbool8_t mcol = __riscv_vmsltu_vx_u32m4_b8(vid, (uint32_t)remaining, vlmax);

        vint32m4_t vcnt0 = __riscv_vmv_v_x_i32m4(0, vlmax);

        for (int j = 0; j < r; ++j) {
            const int32_t *rowp = base + (size_t)j * cols + i;
            vint32m4_t v = __riscv_vle32_v_i32m4_m(mcol, rowp, vlmax);
            vbool8_t mz = __riscv_vmseq_vx_i32m4_b8(v, 0, vlmax);
            vcnt0 = __riscv_vadd_vx_i32m4_m(mz, vcnt0, 1, vlmax);
        }

        const vint32m4_t vr = __riscv_vmv_v_x_i32m4(r, vlmax);
        vint32m4_t vcnt1 = __riscv_vsub_vv_i32m4(vr, vcnt0, vlmax);
        vint32m4_t vmaxcnt = __riscv_vmax_vv_i32m4(vcnt0, vcnt1, vlmax);
        vsum = __riscv_vadd_vv_i32m4_m(mcol, vsum, vmaxcnt, vlmax);
    }

    size_t vl1 = __riscv_vsetvl_e32m1(1);
    vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vl1);
    vint32m1_t red = __riscv_vredsum_vs_i32m4_i32m1(vsum, acc, vlmax);

    int32_t sum = 0;
    __riscv_vse32_v_i32m1(&sum, red, vl1);
    return (int)sum;
}
