/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4435
 * Dataset record id: teacher::codenet_aba4da5f8382572b_simple_seed::grounded_direct_v1
 * sample_id: codenet_aba4da5f8382572b_simple_seed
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
void dijkstra_relax_simple(int n, int can, const int *matrix, int *visited, int *dist) {
    if (can == -1) {
        return;
    }
    visited[can] = 1;
    const int *row = matrix + can * n;
    for (int j = 0; j < n; ++j) {
        int next_dist = row[j] + dist[can];
        if (visited[j] == 0 && next_dist < dist[j]) {
            dist[j] = next_dist;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void dijkstra_relax_simple(int n, int can, const int *matrix, int *visited, int *dist)
{
    if (can == -1) {
        return;
    }

    visited[can] = 1;

    const int dist_can = dist[can];
    const int *row = matrix + (can * n);

    for (int j = 0; j < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));

        vint32m1_t vrow = __riscv_vle32_v_i32m1((const int32_t *)(row + j), vl);
        vint32m1_t vnext = __riscv_vadd_vx_i32m1(vrow, (int32_t)dist_can, vl);

        vint32m1_t vvis = __riscv_vle32_v_i32m1((const int32_t *)(visited + j), vl);
        vbool32_t munvis = __riscv_vmseq_vx_i32m1_b32(vvis, 0, vl);

        vint32m1_t vdist = __riscv_vle32_v_i32m1((const int32_t *)(dist + j), vl);
        vbool32_t mbetter = __riscv_vmslt_vv_i32m1_b32(vnext, vdist, vl);

        vbool32_t mupdate = __riscv_vmand_mm_b32(munvis, mbetter, vl);
        vint32m1_t vnew = __riscv_vmerge_vvm_i32m1(vdist, vnext, mupdate, vl);
        __riscv_vse32_v_i32m1((int32_t *)(dist + j), vnew, vl);

        j += (int)vl;
    }
}
