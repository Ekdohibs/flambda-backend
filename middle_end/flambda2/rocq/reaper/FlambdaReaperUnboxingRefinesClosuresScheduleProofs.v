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

(* The proofs of FlambdaReaperUnboxingRefinesClosuresScheduleSpec.v: those
   of FlambdaReaperUnboxingRefinesClosuresReadProofs.v with the
   derivations that the tables of the schedule have
   (FlambdaReaperScheduleProofs.schedule_derivable) in place of those of
   the least tables. Nothing here needs review. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec FlambdaWellFormedSpec
  FlambdaBindersSpec FlambdaRenameApartSpec FlambdaReaperLeastSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaUnusedStaticsSpec FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperUnboxingRefinesCallsSpec FlambdaReaperLocalFields
  FlambdaReaperUnboxingRefinesClosuresSpec
  FlambdaReaperUnboxingRefinesReachSpec
  FlambdaReaperUnboxingRefinesReach2Spec
  FlambdaReaperUnboxingRefinesWithinSpec
  FlambdaReaperUnboxingRefinesWithin2Spec
  FlambdaReaperUnboxingRefinesWithin3Spec
  FlambdaReaperUnboxingRefinesWithin9Spec
  FlambdaReaperUnboxingRefinesClosuresUpSpec
  FlambdaReaperUnboxingRefinesClosuresUnknownSpec
  FlambdaReaperUnboxingRefinesClosuresLinkSpec
  FlambdaReaperUnboxingRefinesClosuresReadSpec
  FlambdaReaperUnboxingRefinesClosuresPairedSpec
  FlambdaReaperUnboxingRefinesClosuresScheduleSpec.
From OxCamlFlambda2 Require FlambdaReaperLeast FlambdaReaperScheduleSpec
  FlambdaReaperScheduleProofs FlambdaReaperFixFailsSpec
  FlambdaReaperCallingConventionsSpec
  FlambdaReaperUnboxingRefinesWithin9Proofs
  FlambdaReaperUnboxingRefinesClosuresUnknownProofs
  FlambdaReaperUnboxingRefinesClosuresReadProofs
  FlambdaReaperUnboxingRefinesClosuresPairedProofs
  FlambdaReaperSolutionProofs FlambdaReaperWrapperSpec
  FlambdaReaperWrapperShapeProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules. *)
Module RD.
  Import FlambdaReaperUnboxingRefinesClosuresReadProofs.
  Abbreviation derivable_covered := derivable_covered (only parsing).
  Abbreviation flow_reach2_transfer := flow_reach2_transfer (only parsing).
  Abbreviation any_source_in := any_source_in (only parsing).
  Abbreviation sources_in := sources_in (only parsing).
  Abbreviation pull_any_source := pull_any_source (only parsing).
  Abbreviation pull_sources := pull_sources (only parsing).
  Abbreviation transfer_alloc_has_code := transfer_alloc_has_code
    (only parsing).
  Abbreviation transfer_alloc_unknown_code := transfer_alloc_unknown_code
    (only parsing).
  Abbreviation node_eqb_eq := RSP.node_eqb_eq (only parsing).
  Abbreviation mem_node_In := RSP.mem_node_In (only parsing).
End RD.

Module RUP.
  Import FlambdaReaperUnboxingRefinesClosuresUnknownProofs.
  Abbreviation rebuild_repr_upx_link_refines_cc :=
    rebuild_repr_upx_link_refines_cc (only parsing).
  Abbreviation rebuild_repr_upx_link_observably :=
    rebuild_repr_upx_link_observably (only parsing).
  Abbreviation rebuild_repr_upx_link_local :=
    rebuild_repr_upx_link_local (only parsing).
End RUP.

Module PP.
  Import FlambdaReaperUnboxingRefinesClosuresPairedProofs.
  Abbreviation read_link_of_tables_resolved :=
    read_link_of_tables_resolved (only parsing).
  Abbreviation live_calls_ext := live_calls_ext (only parsing).
End PP.

Module SC.
  Import FlambdaReaperScheduleProofs.
  Abbreviation reached_support := reached_support (only parsing).
  Abbreviation stage_ind := stage_ind (only parsing).
End SC.

Module WS.
  Import FlambdaReaperWrapperShapeProofs.
  Abbreviation cinv := cinv (only parsing).
  Abbreviation ci_read := ci_read (only parsing).
  Abbreviation cinv_unit := cinv_unit (only parsing).
  Abbreviation ok_of := ok_of (only parsing).
  Abbreviation cid_constructor := cid_constructor (only parsing).
  Abbreviation cid_not_local := cid_not_local (only parsing).
End WS.

Abbreviation schedule_solution :=
  FlambdaReaperScheduleSpec.schedule_solution (only parsing).

(* Each tuple of the tables of the schedule is derived by the rules with
   no guard false. *)
Lemma schedule_derived (is_local : field -> bool) (F1 : facts)
    (T1 : tables) (a : atom) :
  schedule_solution is_local F1 T1 ->
  holds (solution_of_tables T1) a = true ->
  derivable is_local (graph_of_facts F1)
    (solution_of_tables FlambdaReaperLeast.empty_tables) a.
Proof.
  intros Hs Ha.
  exact (FlambdaReaperScheduleProofs.schedule_derivable is_local F1 T1 a
           (proj1 Hs) Ha).
Qed.

(* ======================================================================== *)
(* The tables of the schedule and the closed ones                           *)
(* ======================================================================== *)

Theorem schedule_flow_below : schedule_flow_below_statement.
Proof.
  intros is_local F1 T1 T' known f id Hs Hc.
  apply RD.flow_reach2_transfer.
  - intros Hm.
    exact (RD.derivable_covered is_local _ _ Hc _ _
             (schedule_derived is_local F1 T1
                (Atom_any_source (Node_variable f)) Hs Hm)).
  - intros a Hm.
    destruct (RD.derivable_covered is_local _ _ Hc _ _
                (schedule_derived is_local F1 T1
                   (Atom_sources (Node_variable f) a) Hs Hm))
      as [[Hs' | Hs'] _]; [ right | left; exact Hs' ].
    exists a. split; [ exact Hs' | split; auto ].
Qed.

Theorem schedule_absent_flow : schedule_absent_flow_statement.
Proof.
  intros is_local F1 T1 known f id Hs Hn.
  destruct (flow_reach2 F1 T1 known f id) eqn:E; [ exfalso | reflexivity ].
  assert (Hno : ∀ a, holds (solution_of_tables T1) a = true ->
                     (a = Atom_any_source (Node_variable f)
                      ∨ ∃ s, a = Atom_sources (Node_variable f) s) ->
                     False).
  { intros a Ha Heq.
    pose proof (schedule_derived is_local F1 T1 a Hs Ha) as Hd.
    assert (Hin : In (Node_variable f) (nodes_of_facts F1)).
    { destruct Heq as [-> | (s & ->)];
        [ eapply RD.any_source_in | eapply RD.sources_in ]; eassumption. }
    apply RD.mem_node_In in Hin. rewrite Hin in Hn. discriminate Hn. }
  assert (Hz : flow_reach2 F1 FlambdaReaperLeast.empty_tables known f id
               = false) by (destruct known; reflexivity).
  apply (RD.flow_reach2_transfer F1 F1 T1 FlambdaReaperLeast.empty_tables
           known f id) in E; [ rewrite Hz in E; discriminate E | | ].
  - intros Ha. exfalso.
    exact (Hno (Atom_any_source (Node_variable f)) Ha (or_introl eq_refl)).
  - intros a Ha. exfalso.
    exact (Hno (Atom_sources (Node_variable f) a) Ha
             (or_intror (ex_intro _ a eq_refl))).
Qed.

(* ======================================================================== *)
(* The link                                                                 *)
(* ======================================================================== *)

(* FlambdaReaperUnboxingRefinesClosuresReadProofs.read_flow_within with
   the tables of the schedule. *)
Lemma schedule_read_flow_within (is_local : field -> bool)
    (r : list (node * node)) (F1 F : facts) (T T1 : tables) (e : expr)
    (known : bool) (f : variable) (id : code_id) :
  schedule_solution is_local F1 T1 ->
  analysis_within_read is_local r F1 F T = true ->
  check_closed is_local F T = true ->
  check_local_reads_used is_local F T = true ->
  renaming_ok r e = true ->
  renamed r (Node_variable f) = Node_variable f ->
  flow_reach2 F1 T1 known f id = true ->
  flow_reach2 F (poisoned_tables F T) known f id = true.
Proof.
  intros Hs Hw Hc Hlr Hok Hf Hreach.
  destruct (FlambdaReaperUnboxingRefinesWithin9Proofs.read_closed is_local r
              F1 F T Hw Hc Hlr) as [Hcl _].
  pose proof (schedule_flow_below is_local F1 T1 _ known f id Hs Hcl Hreach)
    as H.
  assert (Hfp : facts_poison_ok is_local F T (rename_facts r F1) = true).
  { unfold analysis_within_read in Hw. apply andb_prop in Hw as [_ Hw].
    exact Hw. }
  revert H. apply RD.flow_reach2_transfer.
  - intros Ha. apply RD.pull_any_source in Ha. rewrite Hf in Ha. exact Ha.
  - intros a Ha. right. exists (renamed r a).
    apply RD.pull_sources in Ha. rewrite Hf in Ha.
    split; [ exact Ha | split ].
    + exact (RD.transfer_alloc_has_code is_local r e F1 F T Hok Hfp a id).
    + exact (RD.transfer_alloc_unknown_code is_local r e F1 F T Hok Hfp a
               id).
Qed.

Theorem schedule_read_link_upx_link : schedule_read_link_upx_link_statement.
Proof.
  intros is_local r F1 F T T1 e up cc Hs Hw Hc Hlr Hok Hrl.
  unfold upx_link, upx_reach_in_table. unfold read_link in Hrl.
  rewrite forallb_forall in Hrl |- *. intros ap Hap.
  specialize (Hrl ap Hap). cbv beta in Hrl |- *.
  destruct (ap_callee ap) as [f | s | c]; try reflexivity.
  destruct (ap_call_kind ap); try reflexivity.
  cbv iota in Hrl |- *.
  apply forallb_forall. intros [id md] Hid. cbv beta iota.
  destruct (up id && flow_reach2 F1 T1 false f id) eqn:E; [ | reflexivity ].
  apply andb_prop in E as [Hup Hreach]. cbn [negb orb].
  destruct (mem_node (Node_variable f) (nodes_of_facts F1)) eqn:En.
  - cbn [negb orb] in Hrl. apply andb_prop in Hrl as [Hren Hrest].
    apply RD.node_eqb_eq in Hren.
    rewrite forallb_forall in Hrest. specialize (Hrest _ Hid).
    cbv beta iota in Hrest.
    rewrite Hup, (schedule_read_flow_within is_local r F1 F T T1 e false f
                    id Hs Hw Hc Hlr Hok Hren Hreach) in Hrest.
    exact Hrest.
  - rewrite (schedule_absent_flow is_local F1 T1 false f id Hs En) in Hreach.
    discriminate Hreach.
Qed.

(* ======================================================================== *)
(* The calls in code with a use                                             *)
(* ======================================================================== *)

(* A tuple of the facts of a list is a fact of the list. *)
Ltac fact_of H :=
  let fct := fresh "fct" in let Hf := fresh "Hf" in let Hy := fresh "Hy" in
  destruct (FlambdaReaperLeastProofs.AutoWidgets.facts_of_list_in _ _ _ H)
    as [fct [Hf Hy]];
  destruct fct; cbn in Hy; try contradiction;
  destruct Hy as [Hy | []]; try discriminate Hy;
  try (injection Hy as -> -> ->); try (injection Hy as -> ->);
  try (injection Hy as ->).

(* A fact of a list gives its tuple. *)
Ltac in_facts H :=
  cbn [f_alias f_use f_accessor f_constructor f_argument f_parameter
       f_propagate f_alias_if_any_source f_any_usage f_any_source
       f_any_source_if_used facts_of_list];
  apply in_flat_map; eexists; split; [ exact H | left; reflexivity ].

Abbreviation cid := Field_code_id_of_call_witness.

Section UsedCodeIds.

Variable a : acc.
Hypothesis Hinv : WS.cinv a.
Variable is_local : field -> bool.
Variable T : tables.
Hypothesis Hloc : is_local_slots_only is_local.
Hypothesis Hsched : schedule_solution is_local (facts_of_list (acc_facts a)) T.

Abbreviation F := (facts_of_list (acc_facts a)).
Abbreviation G := (graph_of_facts F).
Abbreviation S := (solution_of_tables T).

Lemma sched_closedC : closed is_local G S.
Proof.
  exact (FlambdaReaperSolutionProofs.check_closed_sound is_local F T
           (proj2 Hsched)).
Qed.

Lemma sched_cid_read (x b : node) :
  g_accessor G x cid b -> s_any_usage S x = true.
Proof.
  intros H. cbn in H. fact_of H.
  pose proof (WS.ci_read a Hinv _ _ Hf) as Hu.
  apply (any_usage_input _ _ _ sched_closedC).
  cbn [graph_of_facts g_any_usage]. in_facts Hu.
Qed.

(* A local field escapes off a node of a constructor of that field. *)
Lemma sched_escaping_field (V : tables) (relation : field) (from : node) :
  FlambdaReaperScheduleSpec.reached is_local F V ->
  mem_field_node relation from (t_escaping_field V) = true ->
  ∃ base : node, g_constructor G base relation from
                 ∧ is_local relation = true.
Proof.
  intros HV Hin.
  destruct (SC.reached_support is_local F V HV
              (Atom_escaping_field relation from) Hin)
    as (f & s & V' & _ & _ & Hc).
  inversion Hc; subst. eauto.
Qed.

(* What is aliased from a code id has any usage: the rule that concluded
   the alias, at whatever stage, read the field of the code id. *)
Lemma sched_alias_from_cid (x : node) (c : code_id) :
  s_alias S x (Node_code_id c) = true -> s_any_usage S x = true.
Proof.
  intros H.
  destruct (SC.reached_support is_local F T (proj1 Hsched)
              (Atom_alias x (Node_code_id c)) H)
    as (fs & ss & V & HV & _ & Hcn).
  inversion Hcn; subst;
    repeat match goal with
    | H : g_constructor _ _ _ (Node_code_id _) |- _ =>
      apply (WS.cid_constructor a Hinv) in H; subst
    end;
    try match goal with
    | H : is_local cid = true |- _ =>
      rewrite (WS.cid_not_local is_local Hloc) in H; discriminate
    end;
    try (eapply sched_cid_read; eassumption);
    exfalso;
    repeat match goal with
    | H : g_alias _ _ _ |- _ => cbn in H; fact_of H
    | H : g_propagate _ _ _ _ |- _ => cbn in H; fact_of H
    | H : g_alias_if_any_source _ _ _ _ |- _ => cbn in H; fact_of H
    | H : g_argument _ _ _ _ |- _ => cbn in H; fact_of H
    end;
    try match goal with
    | Hf : _ ∈ acc_facts _ |- _ => pose proof (WS.ok_of a Hinv _ Hf) as Hok;
      cbn in Hok; rewrite ?andb_false_r in Hok; discriminate Hok
    end.
  match goal with
  | H : s_escaping_field _ _ (Node_code_id _) = true |- _ =>
    destruct (sched_escaping_field V _ _ HV H) as (b & Hb & Hl)
  end.
  apply (WS.cid_constructor a Hinv) in Hb. subst.
  rewrite (WS.cid_not_local is_local Hloc) in Hl. discriminate.
Qed.

(* A use of a code id is any usage of it. *)
Lemma sched_used_code_id (c : code_id) :
  s_has_usage S (Node_code_id c) = true ->
  s_any_usage S (Node_code_id c) = true.
Proof.
  set (Pr := fun at0 : atom =>
         match at0 with
         | Atom_has_usage (Node_code_id c) =>
           s_any_usage S (Node_code_id c) = true
         | _ => True
         end).
  intros H. change (Pr (Atom_has_usage (Node_code_id c))).
  apply (SC.stage_ind is_local F T Pr); [ | exact (proj1 Hsched) | exact H ].
  intros f s U at0 _ Hincl _ Hcn.
  destruct Hcn; cbn [Pr]; trivial;
    match goal with |- match ?x with _ => _ end => destruct x end;
    trivial;
  first
    [ match goal with
      | H : s_any_usage (solution_of_tables U) (Node_code_id ?c) = true
        |- _ => exact (Hincl (Atom_any_usage (Node_code_id c)) H)
      end
    | match goal with
      | H : s_alias (solution_of_tables U) ?t (Node_code_id ?c) = true
        |- _ =>
        pose proof (Hincl (Atom_alias t (Node_code_id c)) H) as Hal;
        exact (any_usage_alias _ _ _ sched_closedC _ _
                 (sched_alias_from_cid _ _ Hal) Hal)
      end
    | match goal with
      | H : g_accessor _ _ _ (Node_code_id _) |- _ =>
        exfalso; cbn in H; fact_of H;
        pose proof (WS.ok_of a Hinv _ Hf) as Hok; discriminate Hok
      end
    | match goal with
      | H : g_argument _ _ _ (Node_code_id _) |- _ =>
        exfalso; cbn in H; fact_of H;
        pose proof (WS.ok_of a Hinv _ Hf) as Hok;
        cbn in Hok; rewrite andb_false_r in Hok; discriminate Hok
      end ].
Qed.

End UsedCodeIds.

Theorem schedule_used_code_ids : schedule_used_code_ids_statement.
Proof.
  intros flag is_local u e T Hloc Hsched.
  unfold FlambdaReaperWrapperSpec.check_used_code_ids.
  apply forallb_forall. intros n Hn. destruct n; try reflexivity.
  exact (sched_used_code_id (traverse_unit_acc flag u e)
           (WS.cinv_unit flag u e) is_local T Hloc Hsched c
           (proj2 (RD.mem_node_In _ _) Hn)).
Qed.

Theorem schedule_live_calls_used : schedule_live_calls_used_statement.
Proof.
  intros flag is_local u e T Hloc Hsched.
  apply PP.live_calls_ext. intros c.
  pose proof (schedule_used_code_ids flag is_local u e T Hloc Hsched) as Hu.
  pose proof (FlambdaReaperSolutionProofs.check_closed_sound is_local _ _
                (proj2 Hsched)) as Hcl.
  destruct (mem_node (Node_code_id c) (t_has_usage T)) eqn:Eh.
  - unfold FlambdaReaperWrapperSpec.check_used_code_ids in Hu.
    rewrite forallb_forall in Hu.
    symmetry. exact (Hu _ (proj1 (RD.mem_node_In _ _) Eh)).
  - destruct (mem_node (Node_code_id c) (t_any_usage T)) eqn:Ea;
      [ | reflexivity ].
    pose proof (has_usage_any _ _ _ Hcl (Node_code_id c) Ea) as Hh.
    change (mem_node (Node_code_id c) (t_has_usage T) = true) in Hh.
    rewrite Hh in Eh. discriminate Eh.
Qed.

Theorem schedule_read_link_of_tables_used :
  schedule_read_link_of_tables_used_statement.
Proof.
  intros flag is_local u e T cc up r F1 Hloc Hfrag Hsched Hcc Hres Hok
    Hcalls.
  apply (PP.read_link_of_tables_resolved flag is_local u e T cc up r F1
           Hfrag (proj2 Hsched) Hcc Hres Hok).
  intros ap f Hap Hcallee Hkind Hn.
  rewrite <- (schedule_live_calls_used flag is_local u e T Hloc Hsched).
  exact (Hcalls ap f Hap Hcallee Hkind Hn).
Qed.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

Ltac link_of_read :=
  match goal with
  | Hl : FlambdaReaperScheduleSpec.schedule_solution ?is_local ?F1 ?T1,
    Hw : analysis_within_read ?is_local ?r ?F1 ?F ?T = true,
    Hc : check_closed ?is_local ?F ?T = true,
    Hlr : check_local_reads_used ?is_local ?F ?T = true,
    Hok : renaming_ok ?r ?e = true,
    Hrl : read_link ?up ?cc ?r ?F ?T ?F1 ?e = true |- _ =>
    pose proof (schedule_read_link_upx_link is_local r F1 F T T1 e up cc Hl
                  Hw Hc Hlr Hok Hrl)
  end.

Theorem rebuild_repr_upx_read_schedule_refines_cc :
  rebuild_repr_upx_read_schedule_refines_cc_statement.
Proof.
  intros flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up r.
  intros. link_of_read.
  eapply (RUP.rebuild_repr_upx_link_refines_cc
            flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up);
    eassumption.
Qed.

Theorem rebuild_repr_upx_read_schedule_observably :
  rebuild_repr_upx_read_schedule_observably_statement.
Proof.
  intros flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up r.
  intros. link_of_read.
  eapply (RUP.rebuild_repr_upx_link_observably
            flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up);
    eassumption.
Qed.

Theorem rebuild_repr_upx_read_schedule_local :
  rebuild_repr_upx_read_schedule_local_statement.
Proof.
  intros flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up r.
  intros. link_of_read.
  eapply (RUP.rebuild_repr_upx_link_local
            flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up);
    eassumption.
Qed.

(* The forms with the tables of the unit in place of [read_link], as
   FlambdaReaperUnboxingRefinesClosuresPairedProofs gives them. *)
Ltac read_of_tables thm :=
  hnf; intros; eapply thm; try eassumption;
  refine (PP.read_link_of_tables_resolved _ _ _ _ _ _ _ _ _ _ _ _ _ _ _);
  first
    [ eassumption
    | match goal with H : calls_live _ _ _ |- _ => exact H end ].

Theorem rebuild_repr_upx_tables_schedule_refines_cc :
  rebuild_repr_upx_tables_schedule_refines_cc_statement.
Proof. read_of_tables rebuild_repr_upx_read_schedule_refines_cc. Qed.

Theorem rebuild_repr_upx_tables_schedule_observably :
  rebuild_repr_upx_tables_schedule_observably_statement.
Proof. read_of_tables rebuild_repr_upx_read_schedule_observably. Qed.

Theorem rebuild_repr_upx_tables_schedule_local :
  rebuild_repr_upx_tables_schedule_local_statement.
Proof. read_of_tables rebuild_repr_upx_read_schedule_local. Qed.
