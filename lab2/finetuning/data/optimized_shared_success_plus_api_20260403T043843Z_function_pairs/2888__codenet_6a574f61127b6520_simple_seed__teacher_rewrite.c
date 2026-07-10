/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2888
 * Dataset record id: teacher::codenet_6a574f61127b6520_simple_seed::grounded_direct_v1
 * sample_id: codenet_6a574f61127b6520_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int dfs(int x, int y, int w, int h, const char *c){
    int ret = 1;
    for (int i = 0; i < 4; ++i){
        int nextx = x + (i == 0) - (i == 1);
        int nexty = y + (i == 2) - (i == 3);
        if (nextx >= 0 && nextx < w && nexty >= 0 && nexty < h){
            int idx = nextx * h + nexty;
            if (c[idx] == '.'){
                ret += 1;
            }
        }
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int dfs(int x, int y, int w, int h, const char *c)
{
    static const int32_t dx[4] = {1, -1, 0, 0};
    static const int32_t dy[4] = {0, 0, 1, -1};

    size_t vl32 = __riscv_vsetvl_e32m4(4);

    vint32m4_t vx = __riscv_vmv_v_x_i32m4(x, vl32);
    vint32m4_t vy = __riscv_vmv_v_x_i32m4(y, vl32);
    vint32m4_t vdx = __riscv_vle32_v_i32m4(dx, vl32);
    vint32m4_t vdy = __riscv_vle32_v_i32m4(dy, vl32);

    vint32m4_t vnx = __riscv_vadd_vv_i32m4(vx, vdx, vl32);
    vint32m4_t vny = __riscv_vadd_vv_i32m4(vy, vdy, vl32);

    vbool8_t m_in = __riscv_vmnot_m_b8(__riscv_vmslt_vx_i32m4_b8(vnx, 0, vl32), vl32);
    m_in = __riscv_vmand_mm_b8(m_in, __riscv_vmslt_vx_i32m4_b8(vnx, w, vl32), vl32);
    m_in = __riscv_vmand_mm_b8(m_in, __riscv_vmnot_m_b8(__riscv_vmslt_vx_i32m4_b8(vny, 0, vl32), vl32), vl32);
    m_in = __riscv_vmand_mm_b8(m_in, __riscv_vmslt_vx_i32m4_b8(vny, h, vl32), vl32);

    vuint32m4_t vnx_u = __riscv_vreinterpret_v_i32m4_u32m4(vnx);
    vuint32m4_t vny_u = __riscv_vreinterpret_v_i32m4_u32m4(vny);
    vuint32m4_t vidx =
        __riscv_vadd_vv_u32m4(__riscv_vmul_vx_u32m4(vnx_u, (uint32_t)h, vl32), vny_u, vl32);

    size_t vl8 = __riscv_vsetvl_e8m1(vl32);
    vuint8m1_t vch = __riscv_vluxei32_v_u8m1_m(m_in, (const uint8_t *)c, vidx, vl8);
    vbool8_t m_dot = __riscv_vmseq_vx_u8m1_b8(vch, (uint8_t)'.', vl8);
    m_dot = __riscv_vmand_mm_b8(m_dot, m_in, vl8);
    unsigned long cnt = __riscv_vcpop_m_b8(m_dot, vl8);

    return 1 + (int)cnt;
}
