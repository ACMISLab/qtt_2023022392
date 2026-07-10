/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5181
 * Dataset record id: teacher::codenet_cd3a73a8d3d37166_simple_seed::grounded_direct_v1
 * sample_id: codenet_cd3a73a8d3d37166_simple_seed
 * split: train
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
int isFinish(const int *restrict human, int N) {
    int count = 0;
    int id = -1;
    for (int i = 0; i < N; ++i) {
        int active = (human[i] > 0);
        id = active ? i : id;
        count += active;
    }
    return (count == 1) ? id : -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int isFinish(const int *restrict human, int N)
{
    if (N <= 0) {
        return -1;
    }

    const size_t un = (size_t)N;
    size_t i = 0;

    const size_t vlmax = __riscv_vsetvl_e32m1(un);
    const vuint32m1_t vid_u = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vid = __riscv_vreinterpret_v_u32m1_i32m1(vid_u);
    vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vidsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    while (i < un) {
        const size_t vl = __riscv_vsetvl_e32m1(un - i);
        const vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(human + i), vl);
        const vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(v, 0, vl);

        vcnt = __riscv_vadd_vx_i32m1_m(mpos, vcnt, 1, vl);
        const vint32m1_t vidx = __riscv_vadd_vx_i32m1(vid, (int32_t)i, vl);
        vidsum = __riscv_vadd_vv_i32m1_m(mpos, vidsum, vidx, vl);

        i += vl;
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const int count =
        __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero, vlmax));
    if (count != 1) {
        return -1;
    }

    return __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vidsum, vzero, vlmax));
}
