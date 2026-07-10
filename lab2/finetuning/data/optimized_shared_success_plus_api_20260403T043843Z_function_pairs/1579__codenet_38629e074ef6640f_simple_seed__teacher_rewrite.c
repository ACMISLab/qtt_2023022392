/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1579
 * Dataset record id: teacher::codenet_38629e074ef6640f_simple_seed::grounded_direct_v1
 * sample_id: codenet_38629e074ef6640f_simple_seed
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
int update_grid_step(const char *input, int *visited, int *d, int n, char now) {
    int i;
    int target_dist = -1;
    for (i = 0; i < n; ++i) {
        if (input[i] != 'X' && visited[i] == 0) {
            visited[i] = 1;
            d[i] = d[i] + 1;
            if (input[i] == now && (target_dist < 0 || d[i] < target_dist)) {
                target_dist = d[i];
            }
        }
    }
    return target_dist;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_grid_step(const char *input, int *visited, int *d, int n, char now)
{
    if (n <= 0) {
        return -1;
    }

    const int8_t *in = (const int8_t *)input;
    int32_t *vis = (int32_t *)visited;
    int32_t *dist = (int32_t *)d;

    const int32_t imax = (int32_t)0x7fffffff;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vmin = __riscv_vmv_v_x_i32m1(imax, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint8mf4_t vin = __riscv_vle8_v_i8mf4(in + i, vl);
        vbool32_t m_notx = __riscv_vmsne_vx_i8mf4_b32(vin, (int8_t)'X', vl);

        vint32m1_t vvis = __riscv_vle32_v_i32m1(vis + i, vl);
        vbool32_t m_unvis = __riscv_vmseq_vx_i32m1_b32(vvis, 0, vl);

        vbool32_t m_do = __riscv_vmand_mm_b32(m_notx, m_unvis, vl);

        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1_m(m_do, vis + i, vone, vl);

        vint32m1_t vdist = __riscv_vle32_v_i32m1(dist + i, vl);
        vint32m1_t vdist1 = __riscv_vadd_vx_i32m1(vdist, 1, vl);
        __riscv_vse32_v_i32m1_m(m_do, dist + i, vdist1, vl);

        vbool32_t m_now = __riscv_vmseq_vx_i8mf4_b32(vin, (int8_t)now, vl);
        vbool32_t m_cand = __riscv_vmand_mm_b32(m_do, m_now, vl);

        vint32m1_t vmaxv = __riscv_vmv_v_x_i32m1(imax, vl);
        vint32m1_t vcand = __riscv_vmerge_vvm_i32m1(vmaxv, vdist1, m_cand, vl);
        vmin = __riscv_vmin_vv_i32m1(vmin, vcand, vl);

        i += (int)vl;
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(imax, vlmax);
    vint32m1_t red = __riscv_vredmin_vs_i32m1_i32m1(vmin, vinit, vlmax);

    int32_t out = imax;
    __riscv_vse32_v_i32m1(&out, red, (size_t)1);
    return (out == imax) ? -1 : (int)out;
}
