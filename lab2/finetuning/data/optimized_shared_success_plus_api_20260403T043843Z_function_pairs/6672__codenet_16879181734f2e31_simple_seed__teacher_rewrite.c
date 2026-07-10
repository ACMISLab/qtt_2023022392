/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6672
 * Dataset record id: teacher::codenet_16879181734f2e31_simple_seed::grounded_direct_v1
 * sample_id: codenet_16879181734f2e31_simple_seed
 * split: val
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
int compute_cookie_score(const int *cookie, int r, int c) {
    int result = 0;
    for (int i = 0; i < c; i++) {
        int up = 0;
        for (int j = 0; j < r; j++) {
            if (cookie[j * c + i]) {
                up++;
            }
        }
        result += (up > (r - up)) ? up : (r - up);
    }
    return result;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_cookie_score(const int *cookie, int r, int c)
{
    if (r <= 0 || c <= 0) {
        return 0;
    }

    int result = 0;
    ptrdiff_t stride = (ptrdiff_t)c * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < c; i++) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)r);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);
        vint32m1_t vacc = vzero;

        for (int j = 0; j < r; j += (int)vlmax) {
            size_t remaining = (size_t)(r - j);
            vbool32_t active = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vlmax);

            const int32_t *base = (const int32_t *)(cookie + (ptrdiff_t)j * c + i);
            vint32m1_t v = __riscv_vlse32_v_i32m1_m(active, base, stride, vlmax);
            vbool32_t mnz = __riscv_vmsne_vx_i32m1_b32(v, 0, vlmax);
            mnz = __riscv_vmand_mm_b32(mnz, active, vlmax);

            vint32m1_t vaddend = __riscv_vmerge_vvm_i32m1(vzero, vone, mnz, vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, vaddend, vlmax);
        }

        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        int up = __riscv_vmv_x_s_i32m1_i32(vsum);
        int down = r - up;
        result += (up > down) ? up : down;
    }

    return result;
}
