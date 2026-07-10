/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5327
 * Dataset record id: teacher::codenet_d3a35e405a657cc0_simple_seed::grounded_direct_v1
 * sample_id: codenet_d3a35e405a657cc0_simple_seed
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
int choose_next_node(const int *E, const int *V, const int *C, int n, int none)
{
    int best = none;
    for (int i = 0; i < n; ++i) {
        if (*(E + i) != none && *(V + i) == none && *(C + i) != none) {
            if (best == none || *(C + i) < *(C + best)) {
                best = i;
            }
        }
    }
    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int choose_next_node(const int *E, const int *V, const int *C, int n, int none)
{
    int best = none;
    int best_cost = 2147483647;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vE = __riscv_vle32_v_i32m1((const int32_t *)(E + i), vl);
        vint32m1_t vV = __riscv_vle32_v_i32m1((const int32_t *)(V + i), vl);
        vint32m1_t vC = __riscv_vle32_v_i32m1((const int32_t *)(C + i), vl);

        vbool32_t mE = __riscv_vmsne_vx_i32m1_b32(vE, none, vl);
        vbool32_t mV = __riscv_vmseq_vx_i32m1_b32(vV, none, vl);
        vbool32_t mC = __riscv_vmsne_vx_i32m1_b32(vC, none, vl);
        vbool32_t valid = __riscv_vmand_mm_b32(__riscv_vmand_mm_b32(mE, mV, vl), mC, vl);

        vbool32_t invalid = __riscv_vmnot_m_b32(valid, vl);
        vint32m1_t vcost = __riscv_vmerge_vxm_i32m1(vC, 2147483647, invalid, vl);

        vint32m1_t vinit = __riscv_vmv_v_x_i32m1(2147483647, vl);
        vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vcost, vinit, vl);
        int chunk_min = __riscv_vmv_x_s_i32m1_i32(vred);

        if (chunk_min != 2147483647 && chunk_min < best_cost) {
            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vC, chunk_min, vl);
            vbool32_t msel = __riscv_vmand_mm_b32(valid, meq, vl);
            long lane = __riscv_vfirst_m_b32(msel, vl);
            if (lane >= 0) {
                best = i + (int)lane;
                best_cost = chunk_min;
            }
        }

        i += (int)vl;
    }

    return best;
}
