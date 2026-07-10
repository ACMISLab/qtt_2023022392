/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0688
 * Dataset record id: teacher::codenet_088669314e72bc68_simple_seed::grounded_direct_v1
 * sample_id: codenet_088669314e72bc68_simple_seed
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
void seed_states_simple(const int *facy, const int *facx, int n, int *move_cnt, int *queue_states)
{
    int i = 0;
    while (i < n) {
        move_cnt[i] = 1000000000;
        queue_states[i * 3] = facy[i];
        queue_states[i * 3 + 1] = facx[i];
        queue_states[i * 3 + 2] = 0;
        i++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_states_simple(const int *facy, const int *facx, int n, int *move_cnt, int *queue_states)
{
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(1000000000, vl);
        __riscv_vse32_v_i32m1((int32_t *)(move_cnt + i), vcnt, vl);

        vint32m1_t vy = __riscv_vle32_v_i32m1((const int32_t *)(facy + i), vl);
        vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(facx + i), vl);
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);

        vint32m1x3_t vstate;
        vstate.__val[0] = vy;
        vstate.__val[1] = vx;
        vstate.__val[2] = vz;
        __riscv_vsseg3e32_v_i32m1x3((int32_t *)(queue_states + i * 3), vstate, vl);

        i += (int)vl;
    }
}
