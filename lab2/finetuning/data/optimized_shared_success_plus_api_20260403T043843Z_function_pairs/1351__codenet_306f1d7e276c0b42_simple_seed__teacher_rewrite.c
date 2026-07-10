/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1351
 * Dataset record id: teacher::codenet_306f1d7e276c0b42_simple_seed::grounded_direct_v1
 * sample_id: codenet_306f1d7e276c0b42_simple_seed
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
int mark_hits(int N, int nx, int ny, int *x, int *y) {
    int cnt = 0;
    for (int j = 0; j < N; ++j) {
        int hit = (x[j] == nx) && (y[j] == ny);
        cnt += hit;
        x[j] = hit ? -1 : x[j];
        y[j] = hit ? -1 : y[j];
    }
    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_hits(int N, int nx, int ny, int *x, int *y)
{
    if (N <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)N);
    vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int j = 0; j < N; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(N - j));

        vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(x + j), vl);
        vint32m1_t vy = __riscv_vle32_v_i32m1((const int32_t *)(y + j), vl);

        vbool32_t mx = __riscv_vmseq_vx_i32m1_b32(vx, (int32_t)nx, vl);
        vbool32_t my = __riscv_vmseq_vx_i32m1_b32(vy, (int32_t)ny, vl);
        vbool32_t mh = __riscv_vmand_mm_b32(mx, my, vl);

        vcnt = __riscv_vadd_vx_i32m1_m(mh, vcnt, 1, vl);

        vint32m1_t vx_out = __riscv_vmerge_vxm_i32m1(vx, (int32_t)-1, mh, vl);
        vint32m1_t vy_out = __riscv_vmerge_vxm_i32m1(vy, (int32_t)-1, mh, vl);

        __riscv_vse32_v_i32m1((int32_t *)(x + j), vx_out, vl);
        __riscv_vse32_v_i32m1((int32_t *)(y + j), vy_out, vl);

        j += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vres);
}
