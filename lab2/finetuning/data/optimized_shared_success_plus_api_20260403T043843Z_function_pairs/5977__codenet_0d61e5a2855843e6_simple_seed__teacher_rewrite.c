/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5977
 * Dataset record id: teacher::codenet_0d61e5a2855843e6_simple_seed::whitelist_strict_v1
 * sample_id: codenet_0d61e5a2855843e6_simple_seed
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
void prim_relax_simple(int m, const int *weight, int *vis, int *visit) {
    int i, j;
    for (i = 0; i < m; i++) {
        int min = 0x7fffffff;
        int next = -1;
        for (j = 0; j < m; j++) {
            if (!visit[j] && min > vis[j]) {
                next = j;
                min = vis[j];
            }
        }
        if (next < 0) {
            break;
        }
        visit[next] = 1;
        for (j = 0; j < m; j++) {
            int w = weight[next * m + j];
            if (!visit[j] && vis[j] > w) {
                vis[j] = w;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prim_relax_simple(int m, const int *weight, int *vis, int *visit)
{
    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vint32m1_t vintmax = __riscv_vmv_v_x_i32m1(0x7fffffff, vlmax);

    for (int i = 0; i < m; i++) {
        vint32m1_t vmin_acc = vintmax;

        for (int j = 0; j < m; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(m - j));
            vint32m1_t vvis = __riscv_vle32_v_i32m1((const int32_t *)(vis + j), vl);
            vint32m1_t vvisit = __riscv_vle32_v_i32m1((const int32_t *)(visit + j), vl);
            vbool32_t munvis = __riscv_vmseq_vx_i32m1_b32(vvisit, 0, vl);
            vint32m1_t vcand = __riscv_vmerge_vvm_i32m1(vintmax, vvis, munvis, vl);
            vmin_acc = __riscv_vmin_vv_i32m1_tu(vmin_acc, vmin_acc, vcand, vl);
            j += (int)vl;
        }

        int min = __riscv_vmv_x_s_i32m1_i32(__riscv_vredmin_vs_i32m1_i32m1(vmin_acc, vintmax, vlmax));
        if (min == 0x7fffffff) {
            break;
        }

        int next = -1;
        for (int j = 0; j < m; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(m - j));
            vint32m1_t vvis = __riscv_vle32_v_i32m1((const int32_t *)(vis + j), vl);
            vint32m1_t vvisit = __riscv_vle32_v_i32m1((const int32_t *)(visit + j), vl);
            vbool32_t munvis = __riscv_vmseq_vx_i32m1_b32(vvisit, 0, vl);
            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vvis, min, vl);
            vbool32_t mmatch = __riscv_vmand_mm_b32(munvis, meq, vl);
            long first = __riscv_vfirst_m_b32(mmatch, vl);
            if (first >= 0) {
                next = j + (int)first;
                break;
            }
            j += (int)vl;
        }

        if (next < 0) {
            break;
        }

        visit[next] = 1;

        const int *wrow = weight + (size_t)next * (size_t)m;
        for (int j = 0; j < m; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(m - j));
            vint32m1_t vvis = __riscv_vle32_v_i32m1((const int32_t *)(vis + j), vl);
            vint32m1_t vw = __riscv_vle32_v_i32m1((const int32_t *)(wrow + j), vl);
            vint32m1_t vvisit = __riscv_vle32_v_i32m1((const int32_t *)(visit + j), vl);
            vbool32_t munvis = __riscv_vmseq_vx_i32m1_b32(vvisit, 0, vl);
            vbool32_t mgt = __riscv_vmsgt_vv_i32m1_b32(vvis, vw, vl);
            vbool32_t mupdate = __riscv_vmand_mm_b32(munvis, mgt, vl);
            __riscv_vse32_v_i32m1_m(mupdate, (int32_t *)(vis + j), vw, vl);
            j += (int)vl;
        }
    }
}
