/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6667
 * Dataset record id: teacher::codenet_11c64b4016d2981b_simple_seed::grounded_direct_v1
 * sample_id: codenet_11c64b4016d2981b_simple_seed
 * split: val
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
int collect_points_and_clear(int *restrict bd, int rows) {
    int points = 0;
    int total = rows * 5;
    for (int i = 0; i < total; ++i) {
        int v = bd[i];
        int hit = (v >= 10);
        points += hit ? (v % 10) : 0;
        bd[i] = hit ? 0 : v;
    }
    return points;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_points_and_clear(int *restrict bd, int rows)
{
    int total = rows * 5;
    if (total <= 0) return 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)total);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    int step = (int)vlmax;
    for (; i + step <= total; i += step) {
        size_t vl = vlmax;
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(bd + i), vl);

        vbool32_t m_ge10 = __riscv_vmsge_vx_i32m1_b32(v, 10, vl);
        vbool32_t m_lt10 = __riscv_vmslt_vx_i32m1_b32(v, 10, vl);

        vint32m1_t rem = __riscv_vrem_vx_i32m1(v, 10, vl);
        vint32m1_t addv = __riscv_vmerge_vxm_i32m1(rem, 0, m_lt10, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, addv, vl);

        vint32m1_t cleared = __riscv_vmerge_vxm_i32m1(v, 0, m_ge10, vl);
        __riscv_vse32_v_i32m1((int32_t *)(bd + i), cleared, vl);
    }

    int tail = total - i;
    if (tail) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)tail);
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(bd + i), vl);

        vbool32_t m_ge10 = __riscv_vmsge_vx_i32m1_b32(v, 10, vl);
        vbool32_t m_lt10 = __riscv_vmslt_vx_i32m1_b32(v, 10, vl);

        vint32m1_t rem = __riscv_vrem_vx_i32m1(v, 10, vl);
        vint32m1_t addv = __riscv_vmerge_vxm_i32m1(rem, 0, m_lt10, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, addv, vl);

        vint32m1_t cleared = __riscv_vmerge_vxm_i32m1(v, 0, m_ge10, vl);
        __riscv_vse32_v_i32m1((int32_t *)(bd + i), cleared, vl);
    }

    vint32m1_t acc0 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t sumv = __riscv_vredsum_vs_i32m1_i32m1(vacc, acc0, vlmax);
    int32_t points = 0;
    __riscv_vse32_v_i32m1(&points, sumv, (size_t)1);
    return (int)points;
}
