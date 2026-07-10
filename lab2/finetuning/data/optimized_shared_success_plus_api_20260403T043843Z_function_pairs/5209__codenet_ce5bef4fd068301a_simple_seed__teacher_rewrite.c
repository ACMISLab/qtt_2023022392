/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5209
 * Dataset record id: teacher::codenet_ce5bef4fd068301a_simple_seed::grounded_direct_v1
 * sample_id: codenet_ce5bef4fd068301a_simple_seed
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
void update_visited_from_field(const int *field, int *visited, int n) {
    for (int i = 0; i < n; ++i) {
        int f = field[i];
        int v = visited[i];
        visited[i] = v | (f == 1);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_visited_from_field(const int *field, int *visited, int n)
{
    if (n <= 0) return;

    const int32_t *field32 = (const int32_t *)field;
    int32_t *visited32 = (int32_t *)visited;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vf = __riscv_vle32_v_i32m1(field32 + i, vl);
        vint32m1_t vv = __riscv_vle32_v_i32m1(visited32 + i, vl);

        vbool32_t m_is_one = __riscv_vmseq_vx_i32m1_b32(vf, (int32_t)1, vl);
        vint32m1_t vout = __riscv_vor_vx_i32m1_m(m_is_one, vv, (int32_t)1, vl);
        __riscv_vse32_v_i32m1(visited32 + i, vout, vl);

        i += (int)vl;
    }
}
