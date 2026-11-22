"""Closed-form, batched (GPU) foot-position IK / FK for the Unitree Go2 (and A1/Go1 with other constants).

Conventions
-----------
* Legs are ordered FL, FR, RL, RR. Per leg the joints are (hip/abduction, thigh, calf).
* Foot positions are expressed in the HIP frame of each leg (origin at the abduction axis, x forward,
  y left, z up). Using the hip frame makes the action independent of base pose.
* Isaac Lab's Go2 articulation orders joints "joint-type major":
      [FL_hip, FR_hip, RL_hip, RR_hip, FL_thigh, ..., RR_thigh, FL_calf, ..., RR_calf]
  Set it to False if your joint order is [FL_hip, FL_thigh, FL_calf, FR_hip, ...].

Kinematics (per leg, d = +-hip_offset, l1 = thigh length, l2 = calf length)
---------------------------------------------------------------------------
    planar foot in the leg plane:  x' = -l1 sin(q1) - l2 sin(q1 + q2)
                                   z' = -l1 cos(q1) - l2 cos(q1 + q2)
    foot = Rx(q0) @ (x', d, z')
"""

from __future__ import annotations

import torch

# Go2 geometry (from the official URDF)
L_THIGH = 0.213
L_CALF = 0.213
HIP_OFFSET = 0.0955  # lateral distance hip-axis -> thigh-axis

# Joint limits (URDF)
HIP_LIM = (-1.0472, 1.0472)
THIGH_LIM_FRONT = (-1.5708, 3.4907)
THIGH_LIM_REAR = (-0.5236, 4.5379)
CALF_LIM = (-2.7227, -0.8378)


class Go2FootIK:
    """
    Only accepts joints in IsaacLab convention
    """
    
    def __init__(self, device, l_thigh: float = L_THIGH, l_calf: float = L_CALF,
                 hip_offset: float = HIP_OFFSET, eps: float = 1e-6):
        self.device = device
        self.l1, self.l2, self.eps = l_thigh, l_calf, eps
        # FL, FR, RL, RR -> left legs have +d, right legs -d
        self.d = torch.tensor([1.0, -1.0, 1.0, -1.0], device=device) * hip_offset
        self.q_min = torch.tensor(
            [[HIP_LIM[0], THIGH_LIM_FRONT[0], CALF_LIM[0]]] * 2 + [[HIP_LIM[0], THIGH_LIM_REAR[0], CALF_LIM[0]]] * 2,
            device=device)
        self.q_max = torch.tensor(
            [[HIP_LIM[1], THIGH_LIM_FRONT[1], CALF_LIM[1]]] * 2 + [[HIP_LIM[1], THIGH_LIM_REAR[1], CALF_LIM[1]]] * 2,
            device=device)
        # Reachable range of cos(q2), derived from the calf joint limits (avoids full extension / singularity)
        self.c2_min = float(torch.cos(torch.tensor(CALF_LIM[0])))  # most bent
        self.c2_max = float(torch.cos(torch.tensor(CALF_LIM[1])))  # most extended

    # ---- layout helpers -------------------------------------------------------------------------------------
    def joints_to_legs(self, q: torch.Tensor) -> torch.Tensor:
        """[N,12] (robot joint order) -> [N,4,3] (leg, joint)."""
        return q.view(-1, 3, 4).transpose(1, 2)

    def legs_to_joints(self, q: torch.Tensor) -> torch.Tensor:
        """[N,4,3] -> [N,12] (robot joint order)."""
        return q.transpose(1, 2).reshape(-1, 12)

    # ---- kinematics -----------------------------------------------------------------------------------------
    def fk(self, q: torch.Tensor) -> torch.Tensor:
        """q [N,4,3] -> foot position in hip frame [N,4,3]."""
        q = q.to(device=self.device, dtype=torch.float32)
        q0, q1, q2 = q[..., 0], q[..., 1], q[..., 2]
        x = -self.l1 * torch.sin(q1) - self.l2 * torch.sin(q1 + q2)
        z = -self.l1 * torch.cos(q1) - self.l2 * torch.cos(q1 + q2)
        c0, s0 = torch.cos(q0), torch.sin(q0)
        y = c0 * self.d - s0 * z
        z_out = s0 * self.d + c0 * z
        return torch.stack((x, y, z_out), dim=-1)

    def ik(self, p: torch.Tensor, return_violation: bool = False):
        """Foot position in hip frame [N,4,3] -> joint angles [N,4,3]. Always returns finite values;
        unreachable targets are projected onto the reachable workspace (joint limits).
        ``return_violation``: also return [N] = how far the targets were outside the workspace
        (sum over legs of the knee-cosine clamp + joint-limit clamp, in rad-ish units). 0 = fully reachable."""
        p = p.to(device=self.device, dtype=torch.float32)
        px, py, pz = p[..., 0], p[..., 1], p[..., 2]
        d = self.d

        # 1) abduction: solve  py*cos(q0) + pz*sin(q0) = d   (the '+' branch works for left and right legs)
        r = torch.sqrt(py * py + pz * pz).clamp(min=d.abs() + self.eps)
        q0 = torch.atan2(pz, py) + torch.acos((d / r).clamp(-1.0, 1.0))
        q0 = torch.atan2(torch.sin(q0), torch.cos(q0))  # wrap to [-pi, pi]

        # 2) express the foot in the leg plane
        c0, s0 = torch.cos(q0), torch.sin(q0)
        xp = px
        zp = -s0 * py + c0 * pz

        # 3) knee: law of cosines (knee always bent backwards -> q2 < 0)
        D2 = xp * xp + zp * zp
        c2_raw = (D2 - self.l1 ** 2 - self.l2 ** 2) / (2.0 * self.l1 * self.l2)
        c2 = c2_raw.clamp(self.c2_min, self.c2_max)
        q2 = -torch.acos(c2)

        # 4) thigh
        alpha = torch.atan2(-xp, -zp)
        beta = torch.atan2(self.l2 * torch.sin(q2), self.l1 + self.l2 * torch.cos(q2))
        q1 = alpha - beta

        q = torch.stack((q0, q1, q2), dim=-1)
        q_clamped = torch.max(torch.min(q, self.q_max), self.q_min)
        if not return_violation:
            return q_clamped
        viol = (c2_raw - c2).abs().sum(-1) + (q - q_clamped).abs().sum((-1, -2))
        return q_clamped, viol

    # ---- convenience for the policy ------------------------------------------------------------------------
    def default_foot_pos(self, default_joint_pos: torch.Tensor) -> torch.Tensor:
        """default_joint_pos [N,12] or [12] (robot order) -> nominal foot position [N,4,3] (hip frame)."""
        default_joint_pos = default_joint_pos.to(device=self.device, dtype=torch.float32)
        q = self.joints_to_legs(default_joint_pos.reshape(-1, 12))
        return self.fk(q)

    def foot_target(self, action: torch.Tensor, default_foot: torch.Tensor, scale) -> torch.Tensor:
        """Foot target in hip frame [N,4,3]. ``scale``: float, or per-axis (sx, sy, sz) in metres
        (list / tuple / tensor of shape [3]); the same scale is used for all four legs."""
        action = action.to(device=self.device, dtype=torch.float32)
        default_foot = default_foot.to(device=self.device, dtype=torch.float32)
        scale = torch.as_tensor(scale, dtype=action.dtype, device=action.device)  # scalar or [3] -> broadcasts
        return default_foot + scale * action.view(-1, 4, 3)

    def foot_action_to_joint_targets(self, action: torch.Tensor, default_foot: torch.Tensor, scale,
                                     return_violation: bool = False):
        """action [N,12] = (dx,dy,dz) per leg, leg-major (FL,FR,RL,RR) -> joint targets [N,12] in robot order.
        With ``return_violation`` also returns the per-env IK saturation [N] (see ``ik``)."""
        foot = self.foot_target(action, default_foot, scale)
        if return_violation:
            q, viol = self.ik(foot, return_violation=True)
            return self.legs_to_joints(q), viol
        return self.legs_to_joints(self.ik(foot))

    def foot_vel(self, q: torch.Tensor, qd: torch.Tensor) -> torch.Tensor:
        """Foot velocity in the hip frame [N,4,3] from joint pos q [N,4,3] and joint vel qd [N,4,3] (analytic J qd).
        Use ``joints_to_legs`` to convert the robot-ordered joint tensors first."""
        q = q.to(device=self.device, dtype=torch.float32)
        qd = qd.to(device=self.device, dtype=torch.float32)
        q0, q1, q2 = q[..., 0], q[..., 1], q[..., 2]
        q12 = q1 + q2
        c0, s0 = torch.cos(q0), torch.sin(q0)
        z = -self.l1 * torch.cos(q1) - self.l2 * torch.cos(q12)
        # leg-plane derivatives
        dx1 = -self.l1 * torch.cos(q1) - self.l2 * torch.cos(q12)
        dz1 = self.l1 * torch.sin(q1) + self.l2 * torch.sin(q12)
        dx2 = -self.l2 * torch.cos(q12)
        dz2 = self.l2 * torch.sin(q12)
        # d foot / d q0 = dRx/dq0 @ (x', d, z')
        j0 = torch.stack((torch.zeros_like(z), -s0 * self.d - c0 * z, c0 * self.d - s0 * z), dim=-1)
        j1 = torch.stack((dx1, -s0 * dz1, c0 * dz1), dim=-1)
        j2 = torch.stack((dx2, -s0 * dz2, c0 * dz2), dim=-1)
        return j0 * qd[..., 0:1] + j1 * qd[..., 1:2] + j2 * qd[..., 2:3]


if __name__ == "__main__":
    # Round-trip test: FK -> IK must return the original joints
    ik = Go2FootIK("cpu")
    q = torch.tensor([[0.1, 0.8, -1.5], [-0.1, 0.8, -1.5], [0.1, 1.0, -1.5], [-0.1, 1.0, -1.5]]).repeat(1000, 1, 1)
    q = q + 0.2 * (torch.rand_like(q) - 0.5)
    q = torch.max(torch.min(q, ik.q_max), ik.q_min)
    err = (ik.ik(ik.fk(q)) - q).abs().max()
    print("max round-trip joint error [rad]:", float(err))
    print("nominal foot pos FL (hip frame):", ik.fk(q[:1] * 0 + torch.tensor([0.1, 0.8, -1.5]))[0, 0])
    # unreachable target must stay finite
    far = torch.tensor([[[0.0, 0.0955, -1.0]] * 4])
    print("unreachable target finite:", bool(torch.isfinite(ik.ik(far)).all()))