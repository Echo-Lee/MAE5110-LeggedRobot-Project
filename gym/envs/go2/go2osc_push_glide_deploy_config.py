"""Final push-glide task configuration, flattened from the team implementation.

Only this task is registered. Training uses unfiltered policy targets; playback
and robot deployment add the BRG action EMA (0.095 s by default).
"""

from gym.envs.go2.go2_config import Go2Cfg, Go2RunnerCfg


class Go2OscPushGlideDeployCfg(Go2Cfg):
    class asset(Go2Cfg.asset):
        class robot_layout(Go2Cfg.asset.robot_layout):
            dof_groups = {
                "hip_abduction": [
                    "FL_hip_joint",
                    "FR_hip_joint",
                    "RL_hip_joint",
                    "RR_hip_joint",
                ]
            }

    class command_governor:
        margin = 0.5

    class commands(Go2Cfg.commands):
        braking_range = [0.9, 0.9]
        forward_boundary_probability = 0.0
        forward_centers = [-3.0, -1.0, 0.0, 1.0, 3.0]
        forward_noise_std = 1.0
        forward_uniform_range = [-1.0, 2.0]
        include_standing = True

        class ranges(Go2Cfg.commands.ranges):
            lin_vel_x = [-1.0, 2.0]
            lin_vel_y = 0.3
            yaw_vel = 0.5

        sliding_stop_duration = 1.5
        sliding_stop_min_speed = 0.5
        sliding_stop_probability = 0.5

    class control(Go2Cfg.control):
        ctrl_frequency = 100
        stiffness = {"hip": 20.0, "thigh": 20.0, "calf": 20.0}
        damping = {"hip": 0.5, "thigh": 0.5, "calf": 0.5}
        action_limit = 10.0
        actuation_delay_range = [0.0, 0.02]
        desired_sim_frequency = 500
        joint_target_margin = 0.2

        class joint_target_ramp:
            end = 1500
            slack = 0.4
            start = 1000

    class domain_randomization(Go2Cfg.domain_randomization):
        class episode(Go2Cfg.domain_randomization.episode):
            scale_ranges = {"p_gains": [0.8, 1.2], "d_gains": [0.8, 1.2]}

        class startup(Go2Cfg.domain_randomization.startup):
            contact_friction_range = [0.05, 1.0]

    class env(Go2Cfg.env):
        num_envs = 4096
        episode_length_s = 6.0

    class falls:
        max_tilt = 60.0

    class fast_slides:
        friction_range = [0.05, 0.3]
        probability = 0.2
        speed_range = [1.5, 2.5]

    class friction_changes:
        rate = 0.2
        split_probability = 0.3

    class friction_switch:
        probability = 0.0
        time_range = [1.0, 3.0]

    class init_state(Go2Cfg.init_state):
        root_vel_range = [
            [-1.5, 2.5],
            [0.0, 0.0],
            [-0.05, 0.05],
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
        ]

    class osc:
        clock_follows_speed_target = True
        clock_speed_min_friction = 0.02
        coupling = True
        coupling_moving = 1.0
        coupling_noise_std = 0.25
        coupling_stop = 4.0
        directional_feedback_mode = "offset"
        directional_gain = 0.0
        directional_min_load = 0.05
        directional_min_progress = 0.5
        directional_stance_gate = False
        grf_threshold = 0.1
        init_to = "random"
        init_w_offset = True
        moving_frequency_scale = 1.0
        observations = True
        omega_max = 4.0
        omega_noise_std = 0.25
        omega_offset = 1.5
        omega_stop = 1.0
        process_noise_std = 0.25
        push_gate_speed = 0.1
        reward = True
        sideways_stop_threshold = 0.1
        stance_offset = 1.0
        stop_threshold = 0.2
        timeout_physical_reset_probability = 0.75
        traction_ratio_limit = 2.0
        turning_stop_threshold = 0.1

    class push_robots(Go2Cfg.push_robots):
        interval_s = 5
        push_box_dims = [0.0, 0.0, 0.0]
        toggle = True

    class reward_settings(Go2Cfg.reward_settings):
        cost_of_transport_cap = 5.0
        cost_of_transport_min_speed = 0.5
        cost_of_transport_speed = "travelled"
        foot_clearance_height_reference = 0.01
        joint_limit_margin = 0.1
        mechanical_power_reference_speed = 1.0
        push_load_cap = 0.5
        push_window_saturation = 0.5
        sliding_body_match_width = None
        sliding_clearance_reference = 0.001
        sliding_contact_age_mode = "force"
        sliding_contact_initial_fraction = 0.0
        sliding_contact_ramp_duration = 0.02
        sliding_engagement_max_clearance = 0.001
        sliding_engagement_max_gap = 0.01
        sliding_engagement_min_load = 0.05
        sliding_engagement_min_speed = 0.05
        sliding_lateral_speed_reference = 0.1
        sliding_speed_deadzone = 0.0
        sliding_speed_reference = 0.2
        sliding_speed_reward = "saturated"
        sliding_tracking_width = 0.3
        sliding_vertical_speed_reference = 0.05
        soft_support_load_reference = 0.05
        speed_reference = True
        speed_reference_brake = 0.9
        speed_reference_carve = True
        speed_reference_carve_min_brake = 0.5
        speed_reference_gain = 0.5
        speed_reference_max_brake = 5.0
        speed_reference_max_gain = 2.0
        stance_foot_vertical_speed_reference = 0.1
        stance_force_sliding_epsilon = 0.0001
        stance_force_sliding_gain = 0.0
        stance_force_sliding_min_load = 0.05
        stance_force_sliding_ratio_reference = 0.2
        standing_lift_load = 0.05
        standing_lift_weight = 0.25
        standing_turn_weight = 0.5
        sustained_support_duration = 0.1
        tilt_rate_cap = 4.0
        touchdown_vertical_speed_reference = 0.1
        velocity_tracking_reference_speed = 1.0
        velocity_tracking_reward = "gaussian"
        velocity_tracking_tolerance = 0.5
        yaw_overshoot_tolerance = 0.25
        yaw_tracking_tolerance = 0.25

    class scaling(Go2Cfg.scaling):
        base_ang_vel = [0.3, 0.3, 0.1]
        base_lin_acc = 9.81
        base_lin_vel_hat = 0.4
        clock_speed_obs = 3.0
        contact_friction_hat = 1.0
        contact_friction_obs = 1.0
        dof_pos = [0.2, 0.3, 0.3, 0.2, 0.3, 0.3, 0.2, 0.3, 0.3, 0.2, 0.3, 0.3]
        dof_pos_obs = [0.2, 0.3, 0.3, 0.2, 0.3, 0.3, 0.2, 0.3, 0.3, 0.2, 0.3, 0.3]
        dof_pos_target = [0.2, 0.3, 0.3, 0.2, 0.3, 0.3, 0.2, 0.3, 0.3, 0.2, 0.3, 0.3]
        foot_friction_obs = 1.0
        foot_grf_angle = 1.0
        foot_traction_obs = 1.0
        friction_estimate_obs = 1.0
        governed_commands = [3, 1, 3]
        oscillator_obs = 1.0
        oscillators_vel = 1.0
        projected_gravity = 1.0

    class sensing:
        foot_force_time_constant = 0.02
        foot_load_gain_range = [0.8, 1.2]
        foot_load_noise_std = 0.05
        foot_load_source = "joint_torque"
        foot_traction_gain_range = [0.7, 1.3]
        friction_estimate_gain_range = [0.7, 1.4]
        friction_estimate_noise_std = 0.05
        friction_estimate_time_constant = 0.5

    class state_estimator:
        features = [
            "base_ang_vel",
            "projected_gravity",
            "commands",
            "dof_pos_obs",
            "dof_vel",
            "dof_pos_target",
            "oscillator_obs",
            "base_lin_acc",
            "torques",
            "foot_force_est",
            "foot_traction_est",
            "foot_vel_rel_base",
        ]
        frames = 25
        gradient_steps = 4

        class handover:
            end = 2000
            start = 1500
            velocity_noise = 0.1

        hidden_dims = [512, 256, 128]
        init_path = None
        learn = True
        learning_rate = 0.0003
        normalization_updates = 300
        samples_per_step = 256

        class sensor_noise:
            accelerometer_bias = 0.2
            enabled = True
            std = {
                "base_lin_acc": 0.5,
                "dof_pos_obs": 0.01,
                "dof_vel": 0.1,
                "torques": 0.3,
            }

        stride = 2
        update_interval = 24


class Go2OscPushGlideDeployRunnerCfg(Go2RunnerCfg):
    class actor(Go2RunnerCfg.actor):
        frequency = 100

        class noise(Go2RunnerCfg.actor.noise):
            base_ang_vel = 0.2
            base_lin_vel = 0.1
            dof_vel = 0.5
            foot_traction_obs = 0.1
            projected_gravity = 0.05

        normalize_obs = True
        obs = [
            "base_ang_vel",
            "projected_gravity",
            "governed_commands",
            "dof_pos_obs",
            "dof_vel",
            "dof_pos_target",
            "oscillator_obs",
            "contact_friction_hat",
            "base_lin_vel_hat",
            "clock_speed_obs",
        ]

    class algorithm(Go2RunnerCfg.algorithm):
        GAE_bootstrap_horizon = 2.0
        batch_size = 16384
        discount_horizon = 1.0
        entropy_coef = 0.02
        lam = 0.995
        learning_rate = 1e-05
        lr_range = [1e-05, 0.01]
        max_gradient_steps = 32
        rollout_size = 4096 * 16

    class critic(Go2RunnerCfg.critic):
        hidden_dims = [256, 256, 128]
        obs = [
            "base_height",
            "base_lin_vel",
            "base_ang_vel",
            "projected_gravity",
            "commands",
            "dof_pos_obs",
            "dof_vel",
            "dof_pos_target",
            "oscillator_obs",
            "oscillators_vel",
            "foot_traction_obs",
            "contact_friction_obs",
            "foot_friction_obs",
            "clock_speed_obs",
        ]

        class reward(Go2RunnerCfg.critic.reward):
            class termination_weight(Go2RunnerCfg.critic.reward.termination_weight):
                termination = 5.0

            class weights(Go2RunnerCfg.critic.reward.weights):
                action_rate = 0.01
                action_rate2 = 0.001
                ang_vel_xy = 0.0
                cost_of_transport = 3.0
                cursorial = 0.25
                foot_clearance = 0.0
                foot_vertical_velocity = 0.0
                forward_sliding = 0.0
                glide_drag = 5.0
                joint_limit_margin = 2.0
                joint_velocity_squared = 0.0
                lin_vel_z = 2.0
                loaded_contact_switches = 0.0
                loaded_foot_fraction = 0.0
                mechanical_power = 0.0
                normal_load_change_squared = 0.0
                normal_load_squared = 0.0
                normalized_torques = 0.0
                push_load = 5.0
                soft_foot_support = 0.0
                stance_foot_vertical_velocity = 0.0
                stance_grf = 0.0
                standing = 2.0
                standing_saturation = 4.0
                sustained_foot_support = 0.0
                swing_grf = 0.0
                target_saturation = 1.0
                tilt_rate = 1.0
                torques = 5e-07
                touchdown_vertical_velocity = 0.0
                tracking_ang_vel = 4.0
                yaw_overshoot = 1.0

    class runner(Go2RunnerCfg.runner):
        experiment_name = "go2osc_push_glide_deploy"
        max_iterations = 2000

    runner_class_name = "OscillatorRunner"
