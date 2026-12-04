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

(* The proofs of FlambdaReaperUnboxingRefinesClosuresUsageTablesSpec.v.
   Nothing here needs review. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaPrimitiveModel
  FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec FlambdaWellFormedSpec
  FlambdaBindersSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaUnusedStaticsSpec FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperUnboxingRefinesCallsSpec FlambdaReaperLocalFields
  FlambdaReaperLeastSpec
  FlambdaReaperUnboxingRefinesClosuresSpec
  FlambdaReaperUnboxingRefinesReachSpec
  FlambdaReaperUnboxingRefinesReach2Spec
  FlambdaReaperUnboxingRefinesReach3Spec
  FlambdaReaperUnboxingRefinesWithin2Spec
  FlambdaReaperUnboxingRefinesWithin3Spec
  FlambdaReaperUnboxingRefinesWithin9Spec
  FlambdaReaperUnboxingRefinesClosuresUpSpec
  FlambdaReaperUnboxingRefinesClosuresUnknownSpec
  FlambdaReaperUnboxingRefinesClosuresLinkSpec
  FlambdaReaperUnboxingRefinesClosuresReadSpec
  FlambdaReaperUnboxingRefinesClosuresPairedSpec
  FlambdaReaperUnboxingRefinesClosuresUsageSpec
  FlambdaReaperUnboxingRefinesClosuresUsageRunSpec
  FlambdaReaperUnboxingRefinesClosuresUsageUpSpec
  FlambdaReaperUnboxingRefinesClosuresUsageTablesSpec.
From OxCamlFlambda2 Require FlambdaReaperLeast FlambdaReaperScheduleSpec
  FlambdaReaperScheduleProofs FlambdaReaperLeastProofs
  FlambdaReaperSolutionProofs FlambdaReaperFixFailsSpec
  FlambdaReaperCallingConventionsSpec
  FlambdaReaperUnboxingRefinesWithin9Proofs
  FlambdaReaperUnboxingRefinesClosuresReadProofs
  FlambdaReaperUnboxingRefinesClosuresPairedProofs
  FlambdaReaperUnboxingRefinesClosuresUsageUpProofs
  FlambdaReaperWrapperAutoProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules. *)
Module RD.
  Import FlambdaReaperUnboxingRefinesClosuresReadProofs.
  Abbreviation derivable_covered := derivable_covered (only parsing).
  Abbreviation preimage_renamed := preimage_renamed (only parsing).
  Abbreviation transfer_alloc_has_code := transfer_alloc_has_code
    (only parsing).
  Abbreviation transfer_alloc_unknown_code := transfer_alloc_unknown_code
    (only parsing).
  Abbreviation paired_unknown := paired_unknown (only parsing).
  Abbreviation unknown_usage_in_table := unknown_usage_in_table
    (only parsing).
  Abbreviation calls_callee_variables := calls_callee_variables
    (only parsing).
  Abbreviation renamed_variable := renamed_variable (only parsing).
End RD.

Module SL.
  Import FlambdaReaperSolutionProofs.
  Abbreviation node_eqb_refl := node_eqb_refl (only parsing).
  Abbreviation node_eqb_eq := node_eqb_eq (only parsing).
  Abbreviation field_eqb_refl := field_eqb_refl (only parsing).
  Abbreviation field_eqb_eq := field_eqb_eq (only parsing).
  Abbreviation mem_node_In := mem_node_In (only parsing).
  Abbreviation mem_pair_In := mem_pair_In (only parsing).
End SL.

Module UU.
  Import FlambdaReaperUnboxingRefinesClosuresUsageUpProofs.
  Abbreviation rebuild_repr_usage_link_refines_cc :=
    rebuild_repr_usage_link_refines_cc (only parsing).
  Abbreviation rebuild_repr_usage_link_observably :=
    rebuild_repr_usage_link_observably (only parsing).
  Abbreviation rebuild_repr_usage_link_local :=
    rebuild_repr_usage_link_local (only parsing).
  Abbreviation rebuild_repr_usage_link_with_types_refines_cc :=
    rebuild_repr_usage_link_with_types_refines_cc (only parsing).
  Abbreviation rebuild_repr_usage_link_with_types_local :=
    rebuild_repr_usage_link_with_types_local (only parsing).
  Abbreviation rebuild_repr_usage_link_with_types_observably :=
    rebuild_repr_usage_link_with_types_observably (only parsing).
End UU.

Abbreviation known := (Field_call_witness Known_arity_code_pointer).

(* ======================================================================== *)
(* The check of the witnesses of known arity                                *)
(* ======================================================================== *)

Section Quiet.

Variable is_local : field -> bool.
Variable F : facts.
Variable S : solution.
Variable x w : node.
Hypothesis Hq : known_witnesses_quiet F = true.
Hypothesis Hw : (x, known, w) ∈ f_constructor F.

Abbreviation G := (graph_of_facts F).

Lemma quiet_facts :
  (∀ from, (w, from) ∉ f_alias F) ∧ (∀ from, (w, from) ∉ f_use F)
  ∧ (∀ f b, (w, f, b) ∉ f_accessor F) ∧ (∀ b i, (b, i, w) ∉ f_parameter F)
  ∧ (∀ c from, (c, w, from) ∉ f_propagate F)
  ∧ (∀ c from, (c, w, from) ∉ f_alias_if_any_source F)
  ∧ (∀ c, (c, w) ∉ f_any_source_if_used F)
  ∧ w ∉ f_any_source F ∧ w ∉ f_zero_alloc_source F.
Proof.
  unfold known_witnesses_quiet in Hq. rewrite forallb_forall in Hq.
  pose proof (Hq _ Hw) as H. cbv beta iota in H.
  rewrite SL.field_eqb_refl in H. cbn [negb orb] in H.
  repeat match type of H with
  | _ && _ = true =>
      let H' := fresh "Hc" in apply andb_true_iff in H as [H H']
  end.
  repeat match goal with
  | Hc : forallb _ _ = true |- _ => rewrite forallb_forall in Hc
  end.
  repeat match goal with
  | Hc : negb _ = true |- _ => apply negb_true_iff in Hc
  end.
  repeat split.
  all: try (intros ? Hin; specialize (H _ Hin); cbn beta iota in H;
            rewrite SL.node_eqb_refl in H; discriminate H).
  all: try (intros ? ? Hin;
            match goal with
            | Hc : ∀ t, t ∈ ?l -> _ |- _ =>
                lazymatch type of Hin with _ ∈ l =>
                  specialize (Hc _ Hin); cbn beta iota in Hc;
                  rewrite SL.node_eqb_refl in Hc; discriminate Hc
                end
            end).
  all: try (intros ? Hin;
            match goal with
            | Hc : ∀ t, t ∈ ?l -> _ |- _ =>
                lazymatch type of Hin with _ ∈ l =>
                  specialize (Hc _ Hin); cbn beta iota in Hc;
                  rewrite SL.node_eqb_refl in Hc; discriminate Hc
                end
            end).
  all: intros Hin; apply SL.mem_node_In in Hin; congruence.
Qed.

(* No rule concludes an alias to [w]. *)
Lemma quiet_no_alias (from : node) :
  ~ derivable is_local G S (Atom_alias w from).
Proof.
  destruct quiet_facts as (Ha & Hu & Hacc & Hp & Hpr & Has & Hif & Hin & Hz).
  intros D. inversion D; subst; cbn [graph_of_facts g_alias g_use g_accessor
    g_constructor g_argument g_parameter g_propagate g_alias_if_any_source
    g_any_usage g_any_source g_any_source_if_used g_zero_alloc_source] in *;
    try solve [ eapply Ha; eassumption | eapply Hpr; eassumption
              | eapply Has; eassumption | eapply Hacc; eassumption
              | eapply Hp; eassumption ].
  match goal with
  | H : derivable _ _ _ (Atom_reading_field _ _) |- _ =>
      inversion H; subst; cbn [graph_of_facts g_accessor] in *
  end.
  eapply Hacc; eassumption.
Qed.

Theorem quiet_no_any_source_w :
  ~ derivable is_local G S (Atom_any_source w).
Proof.
  destruct quiet_facts as (Ha & Hu & Hacc & Hp & Hpr & Has & Hif & Hin & Hz).
  intros D. inversion D; subst; cbn [graph_of_facts g_alias g_use g_accessor
    g_constructor g_argument g_parameter g_propagate g_alias_if_any_source
    g_any_usage g_any_source g_any_source_if_used g_zero_alloc_source] in *;
    try solve [ eapply Hin; eassumption | eapply Hz; eassumption
              | eapply Hif; eassumption | eapply Hacc; eassumption
              | eapply Hp; eassumption | eapply Hu; eassumption ].
  eapply quiet_no_alias; eassumption.
Qed.

End Quiet.

Theorem quiet_no_any_source : quiet_no_any_source_statement.
Proof.
  intros is_local F S x w Hq Hw.
  exact (quiet_no_any_source_w is_local F S x w Hq Hw).
Qed.

(* A tuple of the facts of a list is a fact of the list. *)
Ltac fact_of H :=
  let fct := fresh "fct" in let Hf := fresh "Hf" in let Hy := fresh "Hy" in
  destruct (FlambdaReaperLeastProofs.AutoWidgets.facts_of_list_in _ _ _ H)
    as [fct [Hf Hy]];
  destruct fct; cbn in Hy; try contradiction;
  destruct Hy as [Hy | []]; try discriminate Hy;
  try (injection Hy as -> -> ->); try (injection Hy as -> ->);
  try (injection Hy as ->).

(* No fact of the traversal has the witness [kw] of a code dep where the
   check looks: [Hkf] says what the traversal puts into it. *)
Ltac no_fact_into Hkf Hcd :=
  apply forallb_forall;
  let t := fresh "t" in let Ht := fresh "Ht" in
  intros t Ht;
  repeat match goal with p : (_ * _)%type |- _ => destruct p end;
  cbv beta iota;
  match goal with
  | |- negb (node_eqb ?y ?w) = true =>
      let E := fresh "E" in
      destruct (node_eqb y w) eqn:E; [ exfalso | reflexivity ];
      apply SL.node_eqb_eq in E; subst y;
      fact_of Ht;
      match goal with
      | Hf : ?fct ∈ _ |- _ =>
          first
            [ exact (Hkf _ _ _ Hcd Hf (or_introl eq_refl))
            | exact (Hkf _ _ _ Hcd Hf (or_intror (or_introl eq_refl))
                       eq_refl) ]
      end
  end.

Theorem traverse_known_witnesses_quiet :
  traverse_known_witnesses_quiet_statement.
Proof.
  intros flag u e Hres.
  pose proof (FlambdaReaperUnboxingRefinesClosuresPairedProofs
              .witnesses_paired_resolved flag u e Hres) as Hp.
  destruct (FlambdaReaperWrapperAutoProofs.KnownWitnesses.unit_known flag u
              e) as [Hkf Hcons].
  rewrite traverse_unit_acc_facts in Hp |- *.
  set (a := traverse_unit_acc flag u e) in *. clearbody a.
  unfold known_witnesses_quiet. apply forallb_forall.
  intros [[x rel] w] Hin. cbv beta iota.
  destruct (field_eqb rel known) eqn:Er; [ | reflexivity ].
  apply SL.field_eqb_eq in Er. subst rel. cbn [negb orb].
  assert (Hna : mem_node w (f_any_source (facts_of_list (acc_facts a)))
                = false).
  { unfold witnesses_paired in Hp. rewrite forallb_forall in Hp.
    specialize (Hp _ Hin). cbv beta iota in Hp.
    rewrite SL.field_eqb_refl in Hp. cbn [negb orb] in Hp.
    apply andb_prop in Hp as [Hp _]. apply negb_true_iff in Hp. exact Hp. }
  pose proof Hin as Hin'. fact_of Hin'.
  destruct (Hcons _ _ Hf) as [(id & cd & Hcd & Hw) | Hany].
  2: { exfalso.
       assert (H : mem_node w (f_any_source (facts_of_list (acc_facts a)))
                   = true).
       { apply SL.mem_node_In. cbn [facts_of_list f_any_source].
         apply in_flat_map. exists (Fact_any_source w).
         split; [ exact Hany | left; reflexivity ]. }
       rewrite H in Hna. discriminate Hna. }
  subst w.
  rewrite Hna. cbn [negb andb].
  repeat (apply andb_true_iff; split);
    try (cbn [facts_of_list f_zero_alloc_source]; reflexivity);
    no_fact_into Hkf Hcd.
Qed.

(* ======================================================================== *)
(* The link from the tables of the unit                                     *)
(* ======================================================================== *)

Lemma pull_usages (r : list (node * node)) (T : tables) (n m : node) :
  mem_pair n m (t_usages (pull_tables r T)) = true ->
  mem_pair (renamed r n) (renamed r m) (t_usages T) = true.
Proof.
  intros H. apply SL.mem_pair_In in H. apply SL.mem_pair_In.
  cbn [pull_tables t_usages] in H.
  apply in_flat_map in H as ([x y] & Hxy & Hin). cbv beta iota in Hin.
  apply in_prod_iff in Hin as [Hn Hm].
  rewrite (RD.preimage_renamed _ _ _ Hn), (RD.preimage_renamed _ _ _ Hm).
  exact Hxy.
Qed.

Lemma pull_any_usage (r : list (node * node)) (T : tables) (n : node) :
  mem_node n (t_any_usage (pull_tables r T)) = true ->
  mem_node (renamed r n) (t_any_usage T) = true.
Proof.
  intros H. apply SL.mem_node_In in H. apply SL.mem_node_In.
  cbn [pull_tables t_any_usage] in H.
  apply in_flat_map in H as (m & Hm & Hn).
  rewrite (RD.preimage_renamed r n m Hn). exact Hm.
Qed.

Section Link.

Variable flag : reaper_preserve_direct_calls.
Variable is_local : field -> bool.
Variable u : unit_interface.
Variable e : expr.
Variables T T1 : tables.
Variable cc : list node.
Variable up : code_id -> bool.
Variable r : list (node * node).
Variable F1 : facts.
(* The guards that the derivations of the tuples of [T1] read. *)
Variable S0 : solution.
Hypothesis Hslots : is_local_slots_only is_local.
Hypothesis Hfrag : in_flow_fragment e = true.
Hypothesis Hc : check_closed is_local (traverse_unit flag u e) T = true.
Hypothesis Hlr :
  check_local_reads_used is_local (traverse_unit flag u e) T = true.
Hypothesis Hcc : check_cc_closed (traverse_unit flag u e) T cc = true.
Hypothesis Hres : closures_resolved flag u e = true.
Hypothesis Hder : ∀ a : atom,
  holds (solution_of_tables T1) a = true ->
  derivable is_local (graph_of_facts F1) S0 a.
Hypothesis Hq : known_witnesses_quiet F1 = true.
Hypothesis Hok : renaming_ok r e = true.
Hypothesis Hw :
  analysis_within_read is_local r F1 (traverse_unit flag u e) T = true.
Hypothesis Hlive : calls_unknown_live T F1 e.

Abbreviation F := (traverse_unit flag u e).

(* A usage or an any usage of [T1] is one of [T] at the renamed nodes. *)
Lemma link_usage (x : node) (f : variable) :
  renamed r (Node_variable f) = Node_variable f ->
  mem_pair x (Node_variable f) (t_usages T1) = true
  ∨ mem_node x (t_any_usage T1) = true ->
  mem_pair (renamed r x) (Node_variable f) (t_usages T) = true
  ∨ mem_node (renamed r x) (t_any_usage T) = true.
Proof.
  intros Hf H.
  destruct (FlambdaReaperUnboxingRefinesWithin9Proofs.read_closed is_local r
              F1 F T Hw Hc Hlr) as [Hcl _].
  destruct H as [H | H].
  - destruct (RD.derivable_covered is_local _ _ Hcl _ _
                (Hder (Atom_usages x (Node_variable f)) H))
      as [[Hu | Hu] _].
    + left. pose proof (pull_usages r _ _ _ Hu) as H'.
      rewrite Hf in H'. exact H'.
    + right. exact (pull_any_usage r _ _ Hu).
  - right.
    exact (pull_any_usage r _ _
             (RD.derivable_covered is_local _ _ Hcl _ _
                (Hder (Atom_any_usage x) H))).
Qed.

(* A callee with a usage in [T1] is a node of [F1]. *)
Lemma usages_in (x n : node) :
  derivable is_local (graph_of_facts F1) S0 (Atom_usages x n) ->
  In n (nodes_of_facts F1).
Proof.
  intros D. remember (Atom_usages x n) as at0 eqn:E. revert x n E.
  induction D; intros x0 n0 E; try discriminate E; injection E as -> ->.
  - unfold nodes_of_facts. cbn [graph_of_facts g_accessor] in *.
    apply in_or_app. right. apply in_or_app. right. apply in_or_app. left.
    apply in_flat_map. eexists.
    split; [ eassumption | right; left; reflexivity ].
  - unfold nodes_of_facts. cbn [graph_of_facts g_argument] in *.
    do 4 (apply in_or_app; right). apply in_or_app. left.
    apply in_flat_map. eexists.
    split; [ eassumption | right; left; reflexivity ].
  - exact (IHD1 _ _ eq_refl).
Qed.

(* An allocation with any usage in [T1] has any usage in [T], renamed. *)
Lemma link_any_usage (x : node) :
  mem_node x (t_any_usage T1) = true ->
  mem_node (renamed r x) (t_any_usage T) = true.
Proof.
  intros H.
  destruct (FlambdaReaperUnboxingRefinesWithin9Proofs.read_closed is_local r
              F1 F T Hw Hc Hlr) as [Hcl _].
  exact (pull_any_usage r _ _
           (RD.derivable_covered is_local _ _ Hcl _ _
              (Hder (Atom_any_usage x) H))).
Qed.

(* The code named by the witness of unknown arity of an allocation with
   any usage in [T] is in the table, whatever the calls: the witness has
   a use. *)
Lemma any_usage_code (x : node) (id : code_id) :
  alloc_unknown_code F x id = true ->
  mem_node x (t_any_usage T) = true ->
  mem_node (Node_code_id id) cc = true.
Proof.
  intros Halloc Hx.
  pose proof (FlambdaReaperSolutionProofs.check_closed_sound is_local _ _
                Hc) as Hcl.
  destruct (FlambdaReaperCallingConventionsProofs.check_cc_closed_sound _ _ _
              Hcc) as [ccw Hccw].
  unfold alloc_unknown_code in Halloc.
  apply existsb_exists in Halloc as ([[b rel] w] & Hin1 & H1).
  apply andb_true_iff in H1 as [H1 Hex].
  apply andb_true_iff in H1 as [Hb Hrel].
  apply SL.node_eqb_eq in Hb. apply SL.field_eqb_eq in Hrel. subst b rel.
  apply existsb_exists in Hex as ([[w' rel'] c] & Hin2 & H2).
  apply andb_true_iff in H2 as [H2 Hcd].
  apply andb_true_iff in H2 as [Hw' Hrel'].
  apply SL.node_eqb_eq in Hw', Hcd. apply SL.field_eqb_eq in Hrel'.
  subst w' rel' c.
  assert (Hl : is_local (Field_call_witness Unknown_arity_code_pointer)
               = false).
  { destruct (is_local (Field_call_witness Unknown_arity_code_pointer))
      eqn:El; [ | reflexivity ].
    destruct (Hslots _ El) as [(s & Hs) | (s & Hs)]; discriminate Hs. }
  assert (Hwu : s_has_usage (solution_of_tables T) w = true).
  { apply (has_usage_any _ _ _ Hcl).
    exact (any_usage_constructor _ _ _ Hcl _ _ _ Hx Hin1 Hl). }
  exact (FlambdaReaperCallingConventionsSpec.cc_code_id_unknown_arity _ _ _ _
           Hccw _ _ _ Hin1 Hwu Hin2).
Qed.

Lemma usage_run_link_holds : usage_run_link up cc F1 T1 e = true.
Proof.
  pose proof (FlambdaReaperUnboxingRefinesClosuresPairedProofs
              .witnesses_paired_resolved flag u e Hres) as Hp.
  assert (Hfp : facts_poison_ok is_local F T (rename_facts r F1) = true).
  { pose proof Hw as Hw'. unfold analysis_within_read in Hw'.
    apply andb_prop in Hw' as [_ Hw']. exact Hw'. }
  unfold usage_run_link, upx_reach_in_table. apply forallb_forall.
  intros ap Hap.
  destruct (ap_callee ap) as [f | s | c] eqn:Ecallee; try reflexivity.
  destruct (ap_call_kind ap) eqn:Ekind; try reflexivity.
  apply forallb_forall. intros [id md] Hid. cbv beta iota.
  destruct (up id && usage_reach_run F1 T1 false f id) eqn:E;
    [ | reflexivity ].
  cbn [negb orb]. apply andb_prop in E as [_ Hreach].
  assert (Hf : renamed r (Node_variable f) = Node_variable f).
  { apply (RD.renamed_variable r e f Hok).
    apply (proj1 RD.calls_callee_variables e ap Hap).
    rewrite Ecallee. cbn. left. reflexivity. }
  assert (Hgoal : ∀ x : node,
             alloc_unknown_code F (renamed r x) id = true ->
             (mem_pair x (Node_variable f) (t_usages T1)
              || mem_node x (t_any_usage T1)) = true ->
             mem_node (Node_code_id id) cc = true).
  { intros x Hal Hx. apply orb_prop in Hx as [Hx | Hx].
    - assert (Hn : mem_node (Node_variable f) (nodes_of_facts F1) = true).
      { apply SL.mem_node_In.
        exact (usages_in x _ (Hder (Atom_usages x (Node_variable f)) Hx)). }
      pose proof (Hlive ap f Hap Ecallee Ekind Hn) as Hl.
      exact (RD.unknown_usage_in_table flag is_local u e T cc ap f
               (renamed r x) id Hslots Hfrag Hc Hcc Hl Ecallee Ekind
               (link_usage x f Hf (or_introl Hx)) Hal).
    - exact (any_usage_code (renamed r x) id Hal (link_any_usage x Hx)). }
  unfold usage_reach_run in Hreach.
  apply orb_prop in Hreach as [Hk | Hu].
  - (* a witness of known arity *)
    unfold usage_code_known in Hk.
    apply existsb_exists in Hk as ([[x rel] w] & Hin & Hk).
    apply andb_prop in Hk as [Hk Hsrc]. apply andb_prop in Hk as [Hrel Hx].
    apply SL.field_eqb_eq in Hrel. subst rel.
    apply orb_prop in Hsrc as [Has | Hex].
    + exfalso.
      exact (quiet_no_any_source is_local F1 S0 x w Hq Hin
               (Hder (Atom_any_source w) Has)).
    + apply (Hgoal x); [ | exact Hx ].
      apply RD.paired_unknown; [ exact Hp | ].
      apply (RD.transfer_alloc_has_code is_local r e F1 F T Hok Hfp).
      unfold alloc_has_code. apply existsb_exists.
      exists (x, known, w). split; [ exact Hin | ].
      cbv beta iota. rewrite SL.node_eqb_refl, SL.field_eqb_refl, Hex.
      rewrite orb_true_r. reflexivity.
  - (* a witness of unknown arity *)
    cbn [negb andb] in Hu. unfold usage_code in Hu.
    apply existsb_exists in Hu as ([[x rel] w] & Hin & Hu).
    apply andb_prop in Hu as [Hu Hex]. apply andb_prop in Hu as [Hrel Hx].
    apply SL.field_eqb_eq in Hrel. subst rel.
    apply (Hgoal x); [ | exact Hx ].
    apply (RD.transfer_alloc_unknown_code is_local r e F1 F T Hok Hfp).
    unfold alloc_unknown_code. apply existsb_exists.
    exists (x, Field_call_witness Unknown_arity_code_pointer, w).
    split; [ exact Hin | ].
    cbv beta iota. rewrite SL.node_eqb_refl, SL.field_eqb_refl. exact Hex.
Qed.

End Link.

Theorem usage_run_link_of_tables : usage_run_link_of_tables_statement.
Proof.
  intros flag is_local u e T T1 cc up r F1 Hslots Hfrag Hc Hlr Hcc Hres Hs
    Hq Hok Hw Hlive.
  exact (usage_run_link_holds flag is_local u e T T1 cc up r F1
           (solution_of_tables FlambdaReaperLeast.empty_tables) Hslots Hfrag
           Hc Hlr Hcc Hres
           (fun a Ha => FlambdaReaperScheduleProofs.schedule_derivable
                          is_local F1 T1 a (proj1 Hs) Ha)
           Hq Hok Hw Hlive).
Qed.

Theorem usage_run_link_of_least_tables :
  usage_run_link_of_least_tables_statement.
Proof.
  intros flag is_local u e T T1 cc up r F1 Hslots Hfrag Hc Hlr Hcc Hres Hl
    Hq Hok Hw Hlive.
  exact (usage_run_link_holds flag is_local u e T T1 cc up r F1
           (solution_of_tables T1) Hslots Hfrag Hc Hlr Hcc Hres
           (FlambdaReaperLeastProofs.least_derivable is_local F1 T1 Hl)
           Hq Hok Hw Hlive).
Qed.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

(* The statement of FlambdaReaperUnboxingRefinesClosuresUsageUpSpec.v at
   the same arguments, each premise a hypothesis, the link by
   [usage_run_link_of_tables]. *)
Ltac usage_of_tables thm :=
  intros flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up r;
  intros;
  apply (thm flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up);
  match goal with
  | H : ?P |- ?P => exact H
  | |- usage_run_link _ _ _ _ _ = true =>
      apply (usage_run_link_of_tables flag is_local u e T T1 cc up r);
      match goal with
      | H : ?P |- ?P => exact H
      | |- known_witnesses_quiet (traverse_unit _ _ _) = true =>
          apply traverse_known_witnesses_quiet;
          match goal with H : ?P |- ?P => exact H end
      end
  end.

Theorem rebuild_repr_usage_tables_refines_cc :
  rebuild_repr_usage_tables_refines_cc_statement.
Proof. usage_of_tables UU.rebuild_repr_usage_link_refines_cc. Qed.

Theorem rebuild_repr_usage_tables_observably :
  rebuild_repr_usage_tables_observably_statement.
Proof. usage_of_tables UU.rebuild_repr_usage_link_observably. Qed.

Theorem rebuild_repr_usage_tables_local :
  rebuild_repr_usage_tables_local_statement.
Proof. usage_of_tables UU.rebuild_repr_usage_link_local. Qed.

Theorem rebuild_repr_usage_tables_with_types_refines_cc :
  rebuild_repr_usage_tables_with_types_refines_cc_statement.
Proof. usage_of_tables UU.rebuild_repr_usage_link_with_types_refines_cc. Qed.

Theorem rebuild_repr_usage_tables_with_types_local :
  rebuild_repr_usage_tables_with_types_local_statement.
Proof. usage_of_tables UU.rebuild_repr_usage_link_with_types_local. Qed.

Theorem rebuild_repr_usage_tables_with_types_observably :
  rebuild_repr_usage_tables_with_types_observably_statement.
Proof.
  usage_of_tables UU.rebuild_repr_usage_link_with_types_observably.
Qed.

(* ======================================================================== *)
(* The example                                                              *)
(* ======================================================================== *)

Section Example.

Local Abbreviation e := BlockResultExample.unit_expr.
Local Abbreviation T := BlockResultExample.tables.

Lemma example_calls :
  FlambdaReaperFixFailsSpec.calls_of e
  = [BlockResultExample.call_16; BlockResultExample.call_60].
Proof. vm_compute. reflexivity. Qed.

Lemma example_live :
  live_calls (fun c => mem_node (Node_code_id c) (t_any_usage T)) e
  = [BlockResultExample.call_16; BlockResultExample.call_60].
Proof. vm_compute. reflexivity. Qed.

Lemma example_calls_live : calls_unknown_live T BlockResultExample.facts1 e.
Proof.
  intros ap f Hap _ Hk _. rewrite example_calls in Hap.
  rewrite example_live.
  destruct Hap as [<- | [<- | []]]; [ left; reflexivity | ].
  discriminate Hk.
Qed.

End Example.

Theorem usage_tables_example : usage_tables_example_statement.
Proof.
  unfold usage_tables_example_statement. cbv zeta.
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ exact example_calls_live | ].
  vm_compute. reflexivity.
Qed.
