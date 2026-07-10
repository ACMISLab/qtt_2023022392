/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6270
 * Dataset record id: teacher::codenet_dafe0ae8b48ac2ed_simple_seed::whitelist_strict_v1
 * sample_id: codenet_dafe0ae8b48ac2ed_simple_seed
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
int dfs_simple_seed(const unsigned char *f, unsigned char *visited, int n){
    int count = 0;
    for(int i = 0; i < n; ++i){
        int open = f[i] != 0;
        int newly = open & (visited[i] == 0);
        visited[i] = (unsigned char)(visited[i] | open);
        count += newly;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int dfs_simple_seed(const unsigned char *f, unsigned char *visited, int n)
{
    if (n <= 0) {
        return 0;
    }

    size_t vl0 = __riscv_vsetvl_e32m1((size_t)n);
    vuint32m1_t vzero32 = __riscv_vmv_v_x_u32m1(0, vl0);
    vuint32m1_t vacc = vzero32;
    vuint8mf4_t vzero8 = __riscv_vmv_v_x_u8mf4(0, vl0);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vuint8mf4_t vf = __riscv_vle8_v_u8mf4(f + i, vl);
        vuint8mf4_t vv = __riscv_vle8_v_u8mf4(visited + i, vl);

        vbool32_t m_open = __riscv_vmsne_vx_u8mf4_b32(vf, 0, vl);
        vbool32_t m_v0 = __riscv_vmseq_vx_u8mf4_b32(vv, 0, vl);
        vbool32_t m_new = __riscv_vmand_mm_b32(m_open, m_v0, vl);

        vuint8mf4_t vopen = __riscv_vmerge_vxm_u8mf4(vzero8, 1, m_open, vl);
        vuint8mf4_t vvis_new = __riscv_vor_vv_u8mf4(vv, vopen, vl);
        __riscv_vse8_v_u8mf4(visited + i, vvis_new, vl);

        vuint32m1_t vinc = __riscv_vmerge_vxm_u32m1(vzero32, 1, m_new, vl);
        vacc = __riscv_vadd_vv_u32m1(vacc, vinc, vl);

        i += (int)vl;
    }

    vuint32m1_t vred = __riscv_vredsum_vs_u32m1_u32m1(vacc, vzero32, vl0);
    return (int)__riscv_vmv_x_s_u32m1_u32(vred);
}
