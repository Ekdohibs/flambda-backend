(******************************************************************************
 *                                  OxCaml                                    *
 * -------------------------------------------------------------------------- *
 *                               MIT License                                  *
 *                                                                            *
 * Copyright (c) 2026 Jane Street Group LLC                                   *
 * opensource-contacts@janestreet.com                                         *
 *                                                                            *
 * Permission is hereby granted, free of charge, to any person obtaining a    *
 * copy of this software and associated documentation files (the "Software"), *
 * to deal in the Software without restriction, including without limitation  *
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,   *
 * and/or sell copies of the Software, and to permit persons to whom the      *
 * Software is furnished to do so, subject to the following conditions:       *
 *                                                                            *
 * The above copyright notice and this permission notice shall be included    *
 * in all copies or substantial portions of the Software.                     *
 *                                                                            *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR *
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,   *
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL    *
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER *
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING    *
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER        *
 * DEALINGS IN THE SOFTWARE.                                                  *
 ******************************************************************************)

(* The proofs of FlambdaReaperUnboxingRefinesWithin18Spec.v. Nothing here
   needs review.

   [sched_chains]: in the tables of the schedule, a usage [u] of [b] is an
   alias of [b], and a node is an alias of each of its sources, through
   aliases of the tables: an induction on the stages
   (FlambdaReaperScheduleProofs.stage_ind), the rules that conclude a
   usage or a source along an alias reading an alias of the stage. Along a
   chain, the closed tables carry any source, sources, uses and usages as
   in FlambdaReaperUnboxingRefinesWithin13Proofs.v.

   [sched_reach_same]: [reach_same_g] of
   FlambdaReaperUnboxingRefinesWithin15Proofs.v with these chains (where
   the witness [k] is a source of [x], [x] has no any source, for else the
   rule [witness_any_source_usage] would reach [k], which has [x] among
   its usages), and so is [sched_reached_positions_ok]
   ([reached_positions_ok_g]). The statements follow as in
   FlambdaReaperUnboxingRefinesWithin15Proofs.v and
   FlambdaReaperUnboxingRefinesWithin17Proofs.v, the tables of the
   schedule being closed. The example is computed: the premises that are
   tests are one test on each unit ([ext_ok]), and the tables of
   [inflate], closed, are a solution of the schedule
   (FlambdaReaperScheduleProofs.inflate_schedule). *)

From Stdlib Require Import ZArith List Bool PeanoNat.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec
  FlambdaWellFormedSpec FlambdaBindersSpec FlambdaWellKindedSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperSolutionSpec FlambdaReaperSolutionProofs
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaUnusedStaticsSpec FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperLeast FlambdaReaperLeastSpec FlambdaReaperLocalFields
  FlambdaReaperUnboxingRefinesCallsSpec
  FlambdaReaperUnboxingRefinesReachSpec
  FlambdaReaperUnboxingRefinesReach2Spec
  FlambdaReaperUnboxingRefinesReach3Spec
  FlambdaReaperUnboxingRefinesNeverSpec
  FlambdaReaperUnboxingRefinesUnitFlowSpec
  FlambdaReaperUnboxingRefinesWithinSpec
  FlambdaReaperUnboxingRefinesWithin2Spec
  FlambdaReaperUnboxingRefinesWithin3Spec
  FlambdaReaperUnboxingRefinesWithin4Spec
  FlambdaReaperUnboxingRefinesWithin9Spec
  FlambdaReaperUnboxingRefinesWithin13CcSpec
  FlambdaReaperUnboxingRefinesWithin14Spec
  FlambdaReaperUnboxingRefinesWithin15Spec
  FlambdaReaperUnboxingRefinesWithin16Spec
  FlambdaReaperScheduleSpec FlambdaReaperNoLeastSpec
  FlambdaReaperUnboxingRefinesWithin18Spec.
From OxCamlFlambda2 Require FlambdaReaperFlowProofs
  FlambdaReaperCallingConventionsSpec FlambdaReaperCallingConventionsProofs
  FlambdaReaperNeverReturnsSpec
  FlambdaReaperUnboxingRefinesWithin2Proofs
  FlambdaReaperUnboxingRefinesWithin3Proofs
  FlambdaReaperUnboxingRefinesWithin13Proofs
  FlambdaReaperUnboxingRefinesWithin14Proofs
  FlambdaReaperUnboxingRefinesWithin15Proofs
  FlambdaReaperUnboxingRefinesWithin17Proofs
  FlambdaReaperScheduleProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules: an
   alias of a module would copy its whole signature into this file. *)
Module CCP.
  Import FlambdaReaperCallingConventionsProofs.
  Abbreviation rebuild_cc_refines_observably_local :=
    rebuild_cc_refines_observably_local (only parsing).
End CCP.
Module W13P.
  Import FlambdaReaperUnboxingRefinesWithin13Proofs.
  Abbreviation chain := chain (only parsing).
  Abbreviation ch_refl := ch_refl (only parsing).
  Abbreviation ch_step := ch_step (only parsing).
  Abbreviation chain_snoc := chain_snoc (only parsing).
  Abbreviation chain_any_source := chain_any_source (only parsing).
  Abbreviation chain_sources := chain_sources (only parsing).
End W13P.
Module W14P.
  Import FlambdaReaperUnboxingRefinesWithin14Proofs.
  Abbreviation positions_closed := positions_closed (only parsing).
  Abbreviation positions_used_reach_covered :=
    positions_used_reach_covered (only parsing).
  Abbreviation positions_flow3_refines_observably :=
    positions_flow3_refines_observably (only parsing).
  Abbreviation positions_flow3_refines_cc :=
    positions_flow3_refines_cc (only parsing).
  Abbreviation positions_flow3_observably_local :=
    positions_flow3_observably_local (only parsing).
  Abbreviation positions_never_refines_cc :=
    positions_never_refines_cc (only parsing).
  Abbreviation positions_never_observably_local :=
    positions_never_observably_local (only parsing).
  Abbreviation positions_never_refines_observably :=
    positions_never_refines_observably (only parsing).
End W14P.
Module W15P.
  Import FlambdaReaperUnboxingRefinesWithin15Proofs.
  Abbreviation reach_same_g := reach_same_g (only parsing).
  Abbreviation reached_positions_ok_g := reached_positions_ok_g (only parsing).
  Abbreviation changed_witnesses_may_change :=
    changed_witnesses_may_change (only parsing).
  Abbreviation traverse_arguments_called :=
    traverse_arguments_called (only parsing).
  Abbreviation traverse_parameters_sourced :=
    traverse_parameters_sourced (only parsing).
End W15P.
Module W17P.
  Import FlambdaReaperUnboxingRefinesWithin17Proofs.
  Abbreviation well_formed_code_closed := well_formed_code_closed
    (only parsing).
  Abbreviation ret_tables_flow3_wk := ret_tables_flow3_wk (only parsing).
  Abbreviation ret_tables_never_wk := ret_tables_never_wk (only parsing).
End W17P.
Module SP.
  Import FlambdaReaperScheduleProofs.
  Abbreviation stage_ind := stage_ind (only parsing).
  Abbreviation inflate_schedule := inflate_schedule (only parsing).
End SP.
Module X.
  Import FlambdaReaperUnboxing.Examples.
  Abbreviation no_local := no_local (only parsing).
  Abbreviation interface := interface (only parsing).
End X.

(* ======================================================================== *)
(* Chains in the tables of the schedule                                     *)
(* ======================================================================== *)

Section Reach.

Variable F : facts.
Variable T : tables.
Hypothesis HS : schedule_solution (fun _ => false) F T.

Local Abbreviation S := (solution_of_tables T).

Lemma sched_closed : closed (fun _ => false) (graph_of_facts F) S.
Proof. exact (check_closed_sound _ _ T (proj2 HS)). Qed.

(* A usage [u] of [b] is an alias of [b]; [x] is an alias of each of its
   sources: the rules that conclude them read aliases of the stage, which
   the tables keep. *)
Lemma sched_chains (a : atom) :
  holds S a = true ->
  match a with
  | Atom_usages b u => W13P.chain T u b
  | Atom_sources x s => W13P.chain T x s
  | _ => True
  end.
Proof.
  intros Ha.
  apply (SP.stage_ind (fun _ => false) F T
           (fun a => match a with
                     | Atom_usages b u => W13P.chain T u b
                     | Atom_sources x s => W13P.chain T x s
                     | _ => True
                     end)); [ | exact (proj1 HS) | exact Ha ].
  intros f s U a0 HU Hincl IH Hcn.
  destruct Hcn; cbn beta iota; trivial; try apply W13P.ch_refl.
  - exact (W13P.chain_snoc T _ _ _ (IH (Atom_usages to_ usage) H0)
             (Hincl (Atom_alias to_ from) H2)).
  - exact (W13P.ch_step T _ _ _ (Hincl (Atom_alias to_ from) H2)
             (IH (Atom_sources from source) H0)).
Qed.

Lemma sched_usages_chain (b u : node) :
  s_usages S b u = true -> W13P.chain T u b.
Proof. intros H. exact (sched_chains (Atom_usages b u) H). Qed.

Lemma sched_sources_chain (x s : node) :
  s_sources S x s = true -> W13P.chain T x s.
Proof. intros H. exact (sched_chains (Atom_sources x s) H). Qed.

Lemma sched_chain_any_source (p q : node) :
  W13P.chain T p q -> s_any_source S q = true -> s_any_source S p = true.
Proof. exact (W13P.chain_any_source F T sched_closed p q). Qed.

Lemma sched_chain_sources (p q s : node) :
  W13P.chain T p q -> s_sources S q s = true -> s_any_source S p = false ->
  s_sources S p s = true.
Proof. exact (W13P.chain_sources F T sched_closed p q s). Qed.

(* [reach_same] of FlambdaReaperUnboxingRefinesWithin15Proofs.v. A source
   of [x] with a use may come with any source of [x] (a stale tuple); the
   rules of [cannot_change_witness_calling_convention] then reach the
   witness ([reach_same_g]). *)
Lemma sched_reach_same (x y k : node) :
  code_id_read_with_usage F T x = true ->
  (∃ f i, In (f, i, x) (f_argument F)) ->
  (∃ i t, In (y, i, t) (f_parameter F)) ->
  s_has_source S y = true ->
  ((s_usages S y x = true ∧ s_any_usage S y = false)
   ∨ (s_sources S x y = true ∧ s_any_source S x = false)) ->
  witness_may_change F T k = true ->
  s_sources S y k = s_sources S x k.
Proof.
  exact (W15P.reach_same_g F T sched_closed sched_usages_chain
           sched_sources_chain x y k).
Qed.

End Reach.

(* ======================================================================== *)
(* The map                                                                  *)
(* ======================================================================== *)

Theorem sched_reached_positions_ok : sched_reached_positions_ok_statement.
Proof.
  intros is_local r K F1 F T HS.
  exact (W15P.reached_positions_ok_g is_local r K F1 F T (sched_closed F T HS)
           (sched_usages_chain F T HS) (sched_sources_chain F T HS)).
Qed.

Theorem sched_cc_positions_within : sched_cc_positions_within_statement.
Proof.
  intros flag is_local u e T cannot_change pdc r HS Ha Hp Hw.
  exact (sched_reached_positions_ok is_local r _ _ _ T HS Ha Hp
           (W15P.changed_witnesses_may_change _ T cannot_change _ e) Hw).
Qed.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

Theorem sched_cc_positions_flow3_refines_cc :
  sched_cc_positions_flow3_refines_cc_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc nr r
    Hslots Hfrag Hclosed Hlrs Hfrag1 Hok HL Ha Hp Hw Hcalls Hcheck.
  exact (W14P.positions_flow3_refines_cc flag is_local u e T cannot_change
           dominated to_unbox pdc nr r _ Hslots Hfrag Hclosed Hlrs Hfrag1 Hok
           (sched_cc_positions_within flag is_local u e T cannot_change pdc r
              HL Ha Hp Hw)
           Hcalls Hcheck).
Qed.

Theorem sched_cc_positions_flow3_observably_local :
  sched_cc_positions_flow3_observably_local_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc nr r
    Hslots Hfrag Hany Hrk Hwf Hone Hclosed Hlrs Hexact Hccc Hwid Hfrag1 Hok
    HL Ha Hp Hw Hcalls Hcheck.
  exact (W14P.positions_flow3_observably_local flag is_local u e T
           cannot_change dominated to_unbox pdc nr r _ Hslots Hfrag Hany Hrk
           Hwf Hone Hclosed Hlrs Hexact Hccc Hwid Hfrag1 Hok
           (sched_cc_positions_within flag is_local u e T cannot_change pdc r
              HL Ha Hp Hw)
           Hcalls Hcheck).
Qed.

Theorem sched_cc_positions_flow3_refines_observably :
  sched_cc_positions_flow3_refines_observably_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc nr r
    Hslots Hproj Hfrag Hany Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1 Hok
    HL Ha Hp Hw Hcalls Hcheck.
  exact (W14P.positions_flow3_refines_observably flag is_local u e T
           cannot_change dominated to_unbox pdc nr r _ Hslots Hproj Hfrag Hany
           Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1 Hok
           (sched_cc_positions_within flag is_local u e T cannot_change pdc r
              HL Ha Hp Hw)
           Hcalls Hcheck).
Qed.

Theorem sched_cc_positions_never_refines_cc :
  sched_cc_positions_never_refines_cc_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc r
    Hslots Hfrag Hclosed Hlrs Hfrag1 Hok HL Ha Hp Hw Hcalls Hcheck.
  exact (W14P.positions_never_refines_cc flag is_local u e T cannot_change
           dominated to_unbox pdc r _ Hslots Hfrag Hclosed Hlrs Hfrag1 Hok
           (sched_cc_positions_within flag is_local u e T cannot_change pdc r
              HL Ha Hp Hw)
           Hcalls Hcheck).
Qed.

Theorem sched_cc_positions_never_observably_local :
  sched_cc_positions_never_observably_local_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc r
    Hslots Hfrag Hany Hrk Hwf Hone Hclosed Hlrs Hexact Hccc Hwid Hfrag1 Hok
    HL Ha Hp Hw Hcalls Hcheck.
  exact (W14P.positions_never_observably_local flag is_local u e T
           cannot_change dominated to_unbox pdc r _ Hslots Hfrag Hany Hrk Hwf
           Hone Hclosed Hlrs Hexact Hccc Hwid Hfrag1 Hok
           (sched_cc_positions_within flag is_local u e T cannot_change pdc r
              HL Ha Hp Hw)
           Hcalls Hcheck).
Qed.

Theorem sched_cc_positions_never_refines_observably :
  sched_cc_positions_never_refines_observably_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc r
    Hslots Hproj Hfrag Hany Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1 Hok
    HL Ha Hp Hw Hcalls Hcheck.
  exact (W14P.positions_never_refines_observably flag is_local u e T
           cannot_change dominated to_unbox pdc r _ Hslots Hproj Hfrag Hany
           Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1 Hok
           (sched_cc_positions_within flag is_local u e T cannot_change pdc r
              HL Ha Hp Hw)
           Hcalls Hcheck).
Qed.

Theorem sched_cc_positions_auto_refines_observably :
  sched_cc_positions_auto_refines_observably_statement.
Proof.
  intros is_local u e T cannot_change dominated to_unbox pdc nr r
    Hslots Hproj Hfrag Hany Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1 Hok
    HS Hw Hcalls Hcheck.
  exact (W14P.positions_flow3_refines_observably Auto is_local u e T
           cannot_change dominated to_unbox pdc nr r _ Hslots Hproj Hfrag Hany
           Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1 Hok
           (sched_cc_positions_within Auto is_local u e T cannot_change pdc r
              HS
              (W15P.traverse_arguments_called (fun _ => false) u e T
                 (proj2 HS))
              (W15P.traverse_parameters_sourced Auto (fun _ => false) u e T
                 (proj2 HS))
              Hw)
           Hcalls Hcheck).
Qed.

Theorem sched_positions_flow3_ret_wk_observably :
  sched_positions_flow3_ret_wk_observably_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc nr r slots
    Hslots Hproj Hfrag Hany Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1 Hok
    HS Ha Hp Hw Hcalls Hcheck Hwk.
  pose proof (FlambdaReaperFlowProofs.old_premise_local_reads_used flag
                is_local u e T Hslots Hproj) as Hlrs.
  pose proof (sched_cc_positions_within flag is_local u e T cannot_change pdc
                r HS Ha Hp Hw) as Hpos.
  destruct (W14P.positions_closed is_local r _ _ _ T Hpos Hclosed Hlrs)
    as [Hc1 Hlr1].
  exact (W17P.ret_tables_flow3_wk flag is_local u e T _ cannot_change
           dominated to_unbox pdc nr slots Hslots Hfrag Hclosed Hfrag1 Hc1
           Hlr1 Hcalls
           (W14P.positions_used_reach_covered is_local r _ _ _ T e Hok Hpos)
           Hcheck (W17P.well_formed_code_closed u e Hwf)
           (CCP.rebuild_cc_refines_observably_local
              flag is_local u e T cannot_change pdc Hslots Hfrag Hany
              Hrk Hwf Hone Hclosed Hlrs Hexact Hccc Hwid)
           Hwk).
Qed.

Theorem sched_positions_auto_ret_wk_observably :
  sched_positions_auto_ret_wk_observably_statement.
Proof.
  intros is_local u e T cannot_change dominated to_unbox pdc nr r slots
    Hslots Hproj Hfrag Hany Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1 Hok
    HS Hw Hcalls Hcheck Hwk.
  exact (sched_positions_flow3_ret_wk_observably Auto is_local u e T
           cannot_change dominated to_unbox pdc nr r slots Hslots Hproj Hfrag
           Hany Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1 Hok HS
           (W15P.traverse_arguments_called (fun _ => false) u e T (proj2 HS))
           (W15P.traverse_parameters_sourced Auto (fun _ => false) u e T
              (proj2 HS))
           Hw Hcalls Hcheck Hwk).
Qed.

Theorem sched_positions_never_ret_wk_observably :
  sched_positions_never_ret_wk_observably_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc r slots
    Hslots Hproj Hfrag Hany Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1 Hok
    HS Ha Hp Hw Hcalls Hcheck Hwk.
  pose proof (FlambdaReaperFlowProofs.old_premise_local_reads_used flag
                is_local u e T Hslots Hproj) as Hlrs.
  pose proof (sched_cc_positions_within flag is_local u e T cannot_change pdc
                r HS Ha Hp Hw) as Hpos.
  destruct (W14P.positions_closed is_local r _ _ _ T Hpos Hclosed Hlrs)
    as [Hc1 Hlr1].
  exact (W17P.ret_tables_never_wk flag is_local u e T _ cannot_change
           dominated to_unbox pdc _ slots Hslots Hfrag Hclosed Hfrag1 Hc1
           Hlr1 Hcalls
           (W14P.positions_used_reach_covered is_local r _ _ _ T e Hok Hpos)
           Hcheck (W17P.well_formed_code_closed u e Hwf)
           (CCP.rebuild_cc_refines_observably_local
              flag is_local u e T cannot_change pdc Hslots Hfrag Hany
              Hrk Hwf Hone Hclosed Hlrs Hexact Hccc Hwid)
           Hwk).
Qed.

(* ======================================================================== *)
(* A closure of code that the unit does not bind                            *)
(* ======================================================================== *)

(* The premises of [sched_positions_auto_ret_wk_observably_statement] that
   are tests, on a unit with the tables of [inflate], the table
   [cannot_change] derived from them and no renaming. *)
Definition ext_ok (e : expr) : bool :=
  let F := traverse_unit Auto X.interface e in
  let T := inflate X.no_local F 200 empty_tables in
  let cc := derive_cannot_change F T in
  let e1 := first_rebuild Auto X.interface e T cc true in
  in_flow_fragment e && any_kind_arguments e && results_kinded [] [] e
  && well_formed_unit X.interface e && exits_one_value X.interface e
  && check_closed X.no_local F T && check_field_used_exact X.no_local F T
  && check_cc_closed F T cc
  && FlambdaReaperCallingConventionsSpec.check_apply_widgets F T
  && in_heap_fragment e1 && renaming_ok [] e
  && analysis_within_read X.no_local []
       (move_positions (cc_position_map Auto X.interface e T cc true [])
          (traverse_unit Auto X.interface e1))
       F T
  && calls_unboxing_unit_flow3_ret_nr (fun _ => false) X.interface F T cc
       (unit_code_deps Auto X.interface e) [] [] e
  && check_unboxed_reads F T [] []
  && well_kinded_unit [] (unit_return X.interface) (unit_exn X.interface) e.

Lemma ext_examples_ok :
  forallb ext_ok
    (map ExternalCallExample.unit_expr ExternalCallExample.calls)
  = true.
Proof. vm_compute. reflexivity. Qed.

Lemma no_local_slots : is_local_slots_only X.no_local.
Proof. intros f H. discriminate H. Qed.

Theorem sched_external_call_example :
  sched_external_call_example_statement.
Proof.
  intros ck Hck. cbv zeta.
  set (e := ExternalCallExample.unit_expr ck).
  set (F := traverse_unit Auto X.interface e).
  set (T := inflate X.no_local F 200 empty_tables).
  assert (H : ext_ok e = true).
  { pose proof ext_examples_ok as H. rewrite forallb_forall in H.
    apply H. apply in_map. exact Hck. }
  unfold ext_ok in H. cbv zeta in H. fold F T in H.
  apply andb_true_iff in H as [H H14]. apply andb_true_iff in H as [H H13].
  apply andb_true_iff in H as [H H12]. apply andb_true_iff in H as [H H11].
  apply andb_true_iff in H as [H H10]. apply andb_true_iff in H as [H H9].
  apply andb_true_iff in H as [H H8]. apply andb_true_iff in H as [H H7].
  apply andb_true_iff in H as [H H6]. apply andb_true_iff in H as [H H5].
  apply andb_true_iff in H as [H H4]. apply andb_true_iff in H as [H H3].
  apply andb_true_iff in H as [H H2]. apply andb_true_iff in H as [H0 H1].
  exact (sched_positions_auto_ret_wk_observably X.no_local X.interface e T
           (derive_cannot_change F T) [] [] true (fun _ => false) [] []
           no_local_slots (or_introl (fun _ => eq_refl)) H0 H1 H2 H3 H4 H5
           H6 H7 H8 H9 H10 (SP.inflate_schedule X.no_local F 200 H5) H11 H12
           H13 H14).
Qed.
