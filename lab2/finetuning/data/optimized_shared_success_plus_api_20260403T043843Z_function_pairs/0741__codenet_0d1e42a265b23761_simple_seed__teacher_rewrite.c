/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0741
 * Dataset record id: teacher::codenet_0d1e42a265b23761_simple_seed::grounded_direct_v1
 * sample_id: codenet_0d1e42a265b23761_simple_seed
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
int count_runs_gt2_row5(const int grid[restrict static 5][5], int y) {
    int runs = 0;
    for (int x = 0; x < 5; ++x) {
        int cnt = 0;
        int tnt = grid[y][x];
        while (x < 5 && grid[y][x] == tnt) {
            ++cnt;
            ++x;
        }
        --x;
        runs += (cnt > 2);
    }
    return runs;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_runs_gt2_row5(const int grid[restrict static 5][5], int y)
{
    const int32_t *row = (const int32_t *)&grid[y][0];

    for (int i = 0; i < 3; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(3 - i));

        vint32m1_t a = __riscv_vle32_v_i32m1(row + i, vl);
        vint32m1_t b = __riscv_vle32_v_i32m1(row + i + 1, vl);
        vint32m1_t c = __riscv_vle32_v_i32m1(row + i + 2, vl);

        vbool32_t m_ab = __riscv_vmseq_vv_i32m1_b32(a, b, vl);
        vbool32_t m_ac = __riscv_vmseq_vv_i32m1_b32(a, c, vl);
        vbool32_t m = __riscv_vmand_mm_b32(m_ab, m_ac, vl);

        if (__riscv_vcpop_m_b32(m, vl) != 0) {
            return 1;
        }

        i += (int)vl;
    }

    return 0;
}
