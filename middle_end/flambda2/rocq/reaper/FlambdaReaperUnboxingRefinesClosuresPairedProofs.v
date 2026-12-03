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

(* The proofs of FlambdaReaperUnboxingRefinesClosuresPairedSpec.v.

   The invariant of the traversal up to the delayed deps ([pinv]), kept
   by each of its steps ([pstep]): the witnesses that give a code id are
   made nodes, each giving one
   (FlambdaReaperCallingConventionsProofs.wci_inv); no fact is a
   constructor of a call witness of known arity or any source of a made
   node ([quiet_fact]); the witness of known arity of each code dep, and
   its first witness of unknown arity, name its code ([cd_paired]); and
   the call witness of each apply dep is a made node that gives no code
   id ([widget_ok]). The steps that add facts that give a code id make
   the witnesses of those facts ([prepare_code]); those that push an
   apply dep push a witness made after every witness that gives a code id
   ([add_apply]). The delayed deps then add the constructors of the
   witnesses of the closures ([add_closure_dep]), and any source only to
   the call witnesses of the apply deps, to the witness of a closure of
   code with no code dep, and to symbols.

   The link read off the usages follows at each live call from
   FlambdaReaperUnboxingRefinesClosuresReadProofs.unknown_usage_in_table;
   the calls in code with a use are the live calls with the least tables
   by FlambdaReaperWrapperShapeProofs.traverse_used_code_ids and
   [live_calls_ext]; the statements from the tables compose
   [read_link_of_tables_resolved] with those of
   FlambdaReaperUnboxingRefinesClosuresReadProofs.v. The examples are
   computed on goals. *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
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
  FlambdaReaperUnboxingRefinesClosuresSpec
  FlambdaReaperUnboxingRefinesReachSpec
  FlambdaReaperUnboxingRefinesReach2Spec
  FlambdaReaperUnboxingRefinesWithin2Spec
  FlambdaReaperUnboxingRefinesWithin3Spec
  FlambdaReaperUnboxingRefinesWithin9Spec
  FlambdaReaperUnboxingRefinesClosuresUpSpec
  FlambdaReaperUnboxingRefinesClosuresUnknownSpec
  FlambdaReaperUnboxingRefinesClosuresLinkSpec
  FlambdaReaperUnboxingRefinesClosuresReadSpec
  FlambdaReaperUnboxingRefinesClosuresPairedSpec.
From OxCamlFlambda2 Require FlambdaMapProofs FlambdaReaperSolutionProofs
  FlambdaReaperFlowProofs FlambdaReaperCallingConventionsProofs
  FlambdaReaperUnboxingRefinesClosuresReadProofs
  FlambdaReaperWrapperSpec FlambdaReaperWrapperShapeSpec
  FlambdaReaperWrapperShapeProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules: an
   alias of a module would copy its whole signature into this file. *)
Module CCP.
  Import FlambdaReaperCallingConventionsProofs.
  Abbreviation wci_inv := wci_inv (only parsing).
  Abbreviation wstep := wstep (only parsing).
  Abbreviation wstep_refl := wstep_refl (only parsing).
  Abbreviation wstep_trans := wstep_trans (only parsing).
  Abbreviation wstep_clean := wstep_clean (only parsing).
  Abbreviation wstep_push_apply_dep := wstep_push_apply_dep (only parsing).
  Abbreviation wstep_add_code_dep := wstep_add_code_dep (only parsing).
  Abbreviation wstep_known_witness := wstep_known_witness (only parsing).
  Abbreviation wstep_tupled_witnesses :=
    wstep_tupled_witnesses (only parsing).
  Abbreviation wstep_non_tupled_witnesses :=
    wstep_non_tupled_witnesses (only parsing).
  Abbreviation fresh_eq := fresh_eq (only parsing).
  Abbreviation fresh_list_spec := fresh_list_spec (only parsing).
  Abbreviation f_constructor_facts_of_list :=
    f_constructor_facts_of_list (only parsing).
  Abbreviation traverse_unit_witness_code_ids :=
    traverse_unit_witness_code_ids (only parsing).
End CCP.

Module RP.
  Import FlambdaReaperUnboxingRefinesClosuresReadProofs.
  Abbreviation read_link_of_tables := read_link_of_tables (only parsing).
  Abbreviation read_tables_upx_link := read_tables_upx_link (only parsing).
  Abbreviation unknown_usage_in_table :=
    unknown_usage_in_table (only parsing).
  Abbreviation read_any_source_callee_example :=
    read_any_source_callee_example (only parsing).
  Abbreviation rebuild_repr_upx_read_refines_cc :=
    rebuild_repr_upx_read_refines_cc (only parsing).
  Abbreviation rebuild_repr_upx_read_observably :=
    rebuild_repr_upx_read_observably (only parsing).
  Abbreviation rebuild_repr_upx_read_local :=
    rebuild_repr_upx_read_local (only parsing).
  Abbreviation rebuild_repr_upx_read_with_types_refines_cc :=
    rebuild_repr_upx_read_with_types_refines_cc (only parsing).
  Abbreviation rebuild_repr_upx_read_with_types_local :=
    rebuild_repr_upx_read_with_types_local (only parsing).
  Abbreviation rebuild_repr_upx_read_with_types_observably :=
    rebuild_repr_upx_read_with_types_observably (only parsing).
End RP.

Module RSP.
  Import FlambdaReaperSolutionProofs.
  Abbreviation node_eqb_refl := node_eqb_refl (only parsing).
  Abbreviation node_eqb_eq := node_eqb_eq (only parsing).
  Abbreviation field_eqb_refl := field_eqb_refl (only parsing).
  Abbreviation field_eqb_eq := field_eqb_eq (only parsing).
  Abbreviation mem_node_In := mem_node_In (only parsing).
End RSP.

(* ======================================================================== *)
(* The invariant                                                            *)
(* ======================================================================== *)

(* Neither a constructor of a call witness of known arity nor any source
   of a made node. *)
Definition quiet_fact (fct : fact) : bool :=
  match fct with
  | Fact_constructor _ (Field_call_witness Known_arity_code_pointer) _ =>
    false
  | Fact_any_source (Node_made _) => false
  | _ => true
  end.

(* Quiet, and no constructor of the code id of a call witness. *)
Definition plain_fact (fct : fact) : bool :=
  match fct with
  | Fact_constructor _ Field_code_id_of_call_witness _ => false
  | _ => quiet_fact fct
  end.

Lemma plain_quiet (fct : fact) : plain_fact fct = true -> quiet_fact fct = true.
Proof.
  destruct fct as [ | | | b f c | | | | | | | ]; try (intros H; exact H).
  destruct f; intros H; first [ exact H | discriminate H ].
Qed.

Definition no_code_id_on (w : node) (l : list fact) : Prop :=
  ∀ c, ~ Fact_constructor w Field_code_id_of_call_witness c ∈ l.

(* The witness of known arity of [cd] and its first witness of unknown
   arity name [id]. *)
Definition cd_paired (id : code_id) (cd : code_dep) (l : list fact) : Prop :=
  Fact_constructor (cd_known_arity_call_witness cd)
    Field_code_id_of_call_witness (Node_code_id id) ∈ l
  ∧ ∃ (w : node) (rest : list node),
      cd_unknown_arity_call_witnesses cd = w :: rest
      ∧ Fact_constructor w Field_code_id_of_call_witness (Node_code_id id)
        ∈ l.

(* A made node before the counter that gives no code id. *)
Definition widget_ok (a : acc) (w : node) : Prop :=
  ∃ n, w = Node_made n ∧ (n < acc_next a)%positive
       ∧ no_code_id_on (Node_made n) (acc_facts a).

Definition pinv (a : acc) : Prop :=
  CCP.wci_inv a
  ∧ (∀ fct, fct ∈ acc_facts a -> quiet_fact fct = true)
  ∧ (∀ id cd, (id, cd) ∈ acc_code_deps a -> cd_paired id cd (acc_facts a))
  ∧ (∀ d, d ∈ acc_apply_deps a -> widget_ok a (ad_apply_call_witness d)).

(* A step: [wstep], the facts kept, and [pinv] kept. *)
Definition pstep (a a' : acc) : Prop :=
  CCP.wstep a a' ∧ incl (acc_facts a) (acc_facts a') ∧ (pinv a -> pinv a').

Lemma pstep_refl (a : acc) : pstep a a.
Proof.
  split; [ apply CCP.wstep_refl | split; [ apply incl_refl | auto ] ].
Qed.

Lemma pstep_trans (a a' a'' : acc) :
  pstep a a' -> pstep a' a'' -> pstep a a''.
Proof.
  intros (W1 & I1 & P1) (W2 & I2 & P2).
  split; [ exact (CCP.wstep_trans _ _ _ W1 W2) | ].
  split; [ exact (incl_tran I1 I2) | auto ].
Qed.

(* Quiet facts added, that give a code id only at nodes made by the
   step. *)
Lemma pstep_gen (a a' : acc) (l : list fact) :
  CCP.wstep a a' ->
  acc_facts a' = l ++ acc_facts a ->
  (∀ fct, fct ∈ l -> quiet_fact fct = true) ->
  (∀ w c, Fact_constructor w Field_code_id_of_call_witness c ∈ l ->
     ∃ n, w = Node_made n ∧ (acc_next a <= n)%positive) ->
  acc_code_deps a' = acc_code_deps a ->
  acc_apply_deps a' = acc_apply_deps a ->
  pstep a a'.
Proof.
  intros Hw Hf Hq Hc Hcd Had. split; [ exact Hw | ].
  split; [ rewrite Hf; intros x Hx; apply in_or_app; right; exact Hx | ].
  intros (Hwci & Hquiet & Hcds & Hads).
  split; [ exact (proj2 Hw Hwci) | ].
  split; [ | split ].
  - intros fct Hin. rewrite Hf in Hin.
    apply in_app_or in Hin as [Hin | Hin];
      [ exact (Hq _ Hin) | exact (Hquiet _ Hin) ].
  - intros id cd Hin. rewrite Hcd in Hin.
    destruct (Hcds id cd Hin) as (H1 & w & rest & H2 & H3).
    rewrite Hf. split; [ apply in_or_app; right; exact H1 | ].
    exists w, rest. split; [ exact H2 | apply in_or_app; right; exact H3 ].
  - intros d Hd. rewrite Had in Hd.
    destruct (Hads d Hd) as (n & Hn & Hlt & Hno).
    exists n. split; [ exact Hn | split ].
    + pose proof (proj1 Hw). lia.
    + intros c Hin. rewrite Hf in Hin. apply in_app_or in Hin as [Hin | Hin].
      * destruct (Hc _ _ Hin) as (m & Hm & Hle). injection Hm as <-. lia.
      * exact (Hno c Hin).
Qed.

Lemma pstep_plain (a a' : acc) (l : list fact) :
  acc_facts a' = l ++ acc_facts a ->
  (acc_next a <= acc_next a')%positive ->
  (∀ fct, fct ∈ l -> plain_fact fct = true) ->
  acc_code_deps a' = acc_code_deps a ->
  acc_apply_deps a' = acc_apply_deps a ->
  pstep a a'.
Proof.
  intros Hf Hle Hp Hcd Had.
  assert (Hno : ∀ w c,
             ~ Fact_constructor w Field_code_id_of_call_witness c ∈ l).
  { intros w c Hin. specialize (Hp _ Hin). discriminate Hp. }
  apply (pstep_gen a a' l); try assumption.
  - exact (CCP.wstep_clean a a' l Hf Hle Hno).
  - intros fct Hin. exact (plain_quiet _ (Hp _ Hin)).
  - intros w c Hin. destruct (Hno w c Hin).
Qed.

Lemma pstep_same (a a' : acc) :
  acc_facts a' = acc_facts a ->
  (acc_next a <= acc_next a')%positive ->
  acc_code_deps a' = acc_code_deps a ->
  acc_apply_deps a' = acc_apply_deps a ->
  pstep a a'.
Proof.
  intros Hf Hle Hcd Had.
  apply (pstep_plain a a' []); auto; intros fct [].
Qed.

Lemma pstep_add_facts (l : list fact) (a : acc) :
  (∀ fct, fct ∈ l -> plain_fact fct = true) -> pstep a (add_facts l a).
Proof.
  intros Hl. apply (pstep_plain _ _ l); cbn; (reflexivity || lia || auto).
Qed.

Lemma pstep_fresh (a : acc) : pstep a (snd (fresh a)).
Proof. apply pstep_same; cbn; (reflexivity || lia). Qed.

Lemma pstep_fresh_list (n : nat) : ∀ a, pstep a (snd (fresh_list n a)).
Proof.
  induction n as [ | n IH]; intros a; cbn [fresh_list];
    [ apply pstep_refl | ].
  pose proof (pstep_fresh a) as H1.
  destruct (fresh a) as [x a1]. cbn [snd] in H1.
  pose proof (IH a1) as H2.
  destruct (fresh_list n a1) as [xs a2]. cbn [snd] in H2 |- *.
  exact (pstep_trans _ _ _ H1 H2).
Qed.

Lemma pstep_note_simple (s : simple) (a : acc) : pstep a (note_simple s a).
Proof. destruct s; apply pstep_same; cbn; (reflexivity || lia). Qed.

Lemma pstep_fold {A : Type} (f : acc -> A -> acc) (l : list A) (a : acc) :
  (∀ x a, x ∈ l -> pstep a (f a x)) -> pstep a (List.fold_left f l a).
Proof.
  revert a. induction l as [ | x l IH]; intros a H; cbn.
  - apply pstep_refl.
  - eapply pstep_trans; [ apply H; left; reflexivity | ].
    apply IH. intros y b Hy. apply H. right. exact Hy.
Qed.

Lemma pstep_note_simples (l : list simple) (a : acc) :
  pstep a (note_simples l a).
Proof. apply pstep_fold. intros s b _. apply pstep_note_simple. Qed.

Lemma pstep_push_closure_dep (d : closure_dep) (a : acc) :
  pstep a (push_closure_dep d a).
Proof. apply pstep_same; cbn; (reflexivity || lia). Qed.

Ltac psplit H :=
  repeat match type of H with
  | In _ (_ ++ _) => apply in_app_or in H; destruct H as [H | H]
  | In _ (map _ _) =>
    let y := fresh "y" in
    apply in_map_iff in H; destruct H as [y [H _]]
  | In _ (flat_map _ _) =>
    let y := fresh "y" in
    apply in_flat_map in H; destruct H as [y [_ H]]
  | In _ (_ :: _) => destruct H as [H | H]
  | In _ [] => destruct H
  | In _ (match ?t with _ => _ end) => destruct t
  end.

(* Each fact of a list given by a term is plain. *)
Ltac plain_tac :=
  let fct := fresh "fct" in let H := fresh "H" in
  intros fct H; psplit H;
  repeat match goal with y : prod _ _ |- _ => destruct y end;
  cbn in H; subst fct; reflexivity.

Create HintDb pci discriminated.
#[local] Hint Resolve pstep_fresh pstep_fresh_list pstep_note_simple
  pstep_note_simples pstep_push_closure_dep : pci.

(* A chain of steps, from the last. *)
Ltac pauto :=
  cbv zeta;
  match goal with
  | |- pstep ?a ?a => apply pstep_refl
  | |- pstep ?a (snd (?x, ?y)) => change (pstep a y); pauto
  | |- pstep ?a (add_facts ?l ?b) =>
    apply (pstep_trans a b); [ pauto | apply pstep_add_facts; plain_tac ]
  | |- pstep ?a (add_fact ?f ?b) =>
    apply (pstep_trans a b); [ pauto | apply pstep_add_facts; plain_tac ]
  | |- pstep ?a (snd (match ?t with _ => _ end)) =>
    lazymatch type of t with
    | (_ * acc)%type =>
      let Hs := fresh "Hs" in
      assert (Hs : pstep a (snd t)) by pauto;
      let x := fresh "x" in let b := fresh "b" in let E := fresh "E" in
      destruct t as [x b] eqn:E; try rewrite E in Hs; cbn [snd] in Hs;
      apply (pstep_trans a b); [ exact Hs | pauto ]
    | _ => destruct t; pauto
    end
  | |- pstep ?a (match ?t with _ => _ end) =>
    lazymatch type of t with
    | (_ * acc)%type =>
      let Hs := fresh "Hs" in
      assert (Hs : pstep a (snd t)) by pauto;
      let x := fresh "x" in let b := fresh "b" in let E := fresh "E" in
      destruct t as [x b] eqn:E; try rewrite E in Hs; cbn [snd] in Hs;
      apply (pstep_trans a b); [ exact Hs | pauto ]
    | _ => destruct t; pauto
    end
  | |- pstep ?a (snd (?g ?b)) =>
    apply (pstep_trans a b); [ pauto | solve [ eauto with pci ] ]
  | |- pstep ?a (?g ?b) =>
    apply (pstep_trans a b); [ pauto | solve [ eauto with pci ] ]
  end.

Lemma pstep_cond_any_usage (env : traverse_env) (s : simple) (a : acc) :
  pstep a (cond_any_usage env s a).
Proof. unfold cond_any_usage. pauto. Qed.

Lemma pstep_cond_alias (env : traverse_env) (from to_ : node) (a : acc) :
  pstep a (cond_alias env from to_ a).
Proof. unfold cond_alias. pauto. Qed.

Lemma pstep_find_cont (env : traverse_env) (k : continuation) (n : nat)
    (a : acc) :
  pstep a (snd (find_cont env k n a)).
Proof. unfold find_cont. pauto. Qed.

#[local] Hint Resolve pstep_cond_any_usage pstep_cond_alias pstep_find_cont
  : pci.

Lemma pstep_block_deps (base : node) (fields : list simple) (a : acc) :
  pstep a (block_deps base fields a).
Proof. unfold block_deps. pauto. Qed.

#[local] Hint Resolve pstep_block_deps : pci.

Lemma pstep_traverse_prim (env : traverse_env) (x : variable) (p : prim)
    (args : list simple) (a : acc) :
  pstep a (traverse_prim env x p args a).
Proof.
  unfold traverse_prim.
  destruct p as [ u | b | v | h | r ]; [ destruct u | destruct b | destruct v
    | destruct h | destruct r ]; pauto.
Qed.

Lemma pstep_record_set (env : traverse_env)
    (closures : list (node * option code_id))
    (function_slots : list (function_slot * node))
    (value_slots : list (value_slot * simple)) (a : acc) :
  pstep a (record_set_of_closures_deps env closures function_slots
             value_slots a).
Proof.
  unfold record_set_of_closures_deps. apply pstep_fold.
  intros [base code] b _. pauto.
Qed.

Lemma pstep_closures_of_set (x : variable) (slot : function_slot)
    (others : list (function_slot * variable))
    (function_decls : list (function_slot * code_id)) (a : acc) :
  pstep a (snd (closures_of_set x slot others function_decls a)).
Proof.
  revert a. induction function_decls as [ | [f id] decls IH]; intros a;
    cbn [closures_of_set].
  - apply pstep_refl.
  - destruct (if Pos.eqb f slot then _ else _) as [name b] eqn:E.
    assert (Hb : pstep a b).
    { destruct (Pos.eqb f slot);
        [ injection E as _ <-; apply pstep_refl | ].
      destruct (lookup f others);
        [ injection E as _ <-; apply pstep_refl | ].
      pose proof (pstep_fresh a) as H. rewrite E in H. exact H. }
    specialize (IH b).
    destruct (closures_of_set x slot others decls b) as [rest c].
    exact (pstep_trans _ _ _ Hb IH).
Qed.

#[local] Hint Resolve pstep_traverse_prim pstep_record_set
  pstep_closures_of_set : pci.

Lemma pstep_traverse_named (env : traverse_env) (x : variable)
    (defining_expr : named) (a : acc) :
  pstep a (traverse_named env x defining_expr a).
Proof.
  unfold traverse_named, traverse_closure_of_set.
  destruct defining_expr; pauto.
Qed.

Lemma pstep_traverse_static_binding (env : traverse_env)
    (binding : static_binding) (a : acc) :
  pstep a (traverse_static_binding env binding a).
Proof.
  unfold traverse_static_binding, boxed_number_facts.
  destruct binding as [ | | s const]; [ pauto | pauto | ].
  destruct const; pauto.
Qed.

(* ======================================================================== *)
(* The witnesses of code                                                    *)
(* ======================================================================== *)

Ltac acc_cbn :=
  cbn [fresh fst snd acc_next acc_facts acc_code_deps acc_apply_deps
       acc_closure_deps acc_symbols add_facts add_fact].

(* A fact of a list given by a term, found by trying each place. *)
Ltac in_tac :=
  first
    [ left; reflexivity
    | right; in_tac
    | apply in_or_app; first [ left; in_tac | right; in_tac ] ].

Ltac acc_cbn_in H :=
  cbn [fresh fst snd acc_next acc_facts acc_code_deps acc_apply_deps
       acc_closure_deps acc_symbols add_facts add_fact] in H.

(* The facts given by a term that give a code id are at [Node_made n],
   with [n] at least the counter [k]. *)
Ltac cid_tac k :=
  let w := fresh "w" in let c := fresh "c" in let H := fresh "H" in
  intros w c H; psplit H;
  repeat match goal with y : prod _ _ |- _ => destruct y end;
  cbn in H; try discriminate H;
  injection H; intros; subst; eexists; split; [ reflexivity | lia ].

Lemma pstep_known_witness (id : code_id) (params returns : list node)
    (exn : node) (a : acc) :
  pstep a (snd (create_known_arity_call_witness id params returns exn a))
  ∧ Fact_constructor
      (fst (create_known_arity_call_witness id params returns exn a))
      Field_code_id_of_call_witness (Node_code_id id)
    ∈ acc_facts (snd (create_known_arity_call_witness id params returns exn
                        a)).
Proof.
  split.
  - eapply (pstep_gen a _ _ (CCP.wstep_known_witness id params returns exn
                                a)).
    + unfold create_known_arity_call_witness. acc_cbn. reflexivity.
    + plain_tac.
    + cid_tac (acc_next a).
    + unfold create_known_arity_call_witness. acc_cbn. reflexivity.
    + unfold create_known_arity_call_witness. acc_cbn. reflexivity.
  - unfold create_known_arity_call_witness. acc_cbn.
    apply in_or_app. left. apply in_or_app. right. apply in_or_app. right.
    right. left. reflexivity.
Qed.

Lemma pstep_tupled_witnesses (id : code_id) (params returns : list node)
    (exn : node) (a : acc) :
  pstep a (snd (create_unknown_arity_tupled_call_witnesses id params returns
                  exn a))
  ∧ ∃ (w : node) (rest : list node),
      fst (create_unknown_arity_tupled_call_witnesses id params returns exn
             a) = w :: rest
      ∧ Fact_constructor w Field_code_id_of_call_witness (Node_code_id id)
        ∈ acc_facts (snd (create_unknown_arity_tupled_call_witnesses id
                            params returns exn a)).
Proof.
  split.
  - eapply (pstep_gen a _ _ (CCP.wstep_tupled_witnesses id params returns
                                exn a)).
    + unfold create_unknown_arity_tupled_call_witnesses. acc_cbn.
      reflexivity.
    + plain_tac.
    + cid_tac (acc_next a).
    + unfold create_unknown_arity_tupled_call_witnesses. acc_cbn.
      reflexivity.
    + unfold create_unknown_arity_tupled_call_witnesses. acc_cbn.
      reflexivity.
  - unfold create_unknown_arity_tupled_call_witnesses. acc_cbn.
    eexists _, []. split; [ reflexivity | ].
    apply in_or_app. left. apply in_or_app. right. apply in_or_app. left.
    right. left. reflexivity.
Qed.

Lemma witness_deps_spec (id : code_id) (returns : list node) (exn : node)
    (pw : list (list node * node)) (a : acc) :
  ∃ l,
    acc_facts (unknown_arity_witness_deps id returns exn pw a)
    = l ++ acc_facts a
    ∧ (acc_next a
       <= acc_next (unknown_arity_witness_deps id returns exn pw a))%positive
    ∧ acc_code_deps (unknown_arity_witness_deps id returns exn pw a)
      = acc_code_deps a
    ∧ acc_apply_deps (unknown_arity_witness_deps id returns exn pw a)
      = acc_apply_deps a
    ∧ (∀ fct, fct ∈ l -> quiet_fact fct = true)
    ∧ (∀ w c, Fact_constructor w Field_code_id_of_call_witness c ∈ l ->
         w ∈ map snd pw)
    ∧ (∀ g w rest, pw = (g, w) :: rest ->
         Fact_constructor w Field_code_id_of_call_witness (Node_code_id id)
         ∈ l).
Proof.
  revert a. induction pw as [ | [first witness] rest IH]; intros a;
    cbn [unknown_arity_witness_deps].
  - exists []. split; [ reflexivity | split; [ lia | ] ].
    split; [ reflexivity | split; [ reflexivity | ] ].
    split; [ intros fct [] | split; [ intros w c [] | ] ].
    intros g w rest H. discriminate H.
  - destruct rest as [ | [g nw] rest'].
    + eexists. split;
        [ cbn [acc_facts add_facts]; rewrite app_assoc; reflexivity | ].
      split; [ cbn; lia | split; [ reflexivity | split; [ reflexivity | ] ] ].
      split; [ plain_tac | split ].
      * intros w c H. psplit H;
          repeat match goal with y : prod _ _ |- _ => destruct y end;
          cbn in H; try discriminate H.
        injection H; intros; subst. left. reflexivity.
      * intros g w rest H. injection H as <- <- <-.
        apply in_or_app. right. apply in_or_app. right. left. reflexivity.
    + cbv zeta. acc_cbn.
      match goal with
      | |- context [unknown_arity_witness_deps id returns exn _ ?t] =>
        destruct (IH t) as (l & Hl & Hle & Hcd & Had & Hq & Hc & _)
      end.
      eexists. split.
      * rewrite Hl. acc_cbn. rewrite !app_assoc. reflexivity.
      * acc_cbn. acc_cbn_in Hle. acc_cbn_in Hcd. acc_cbn_in Had.
        split; [ lia | split; [ exact Hcd | split; [ exact Had | ] ] ].
        split; [ | split ].
        -- intros fct Hin.
           repeat (apply in_app_or in Hin as [Hin | Hin]);
             first [ exact (Hq _ Hin) | revert fct Hin; plain_tac ].
        -- intros w c Hin.
           repeat (apply in_app_or in Hin as [Hin | Hin]);
             first
               [ right; exact (Hc _ _ Hin)
               | psplit Hin;
                 repeat match goal with y : prod _ _ |- _ => destruct y end;
                 cbn in Hin; try discriminate Hin;
                 injection Hin; intros; subst; left; reflexivity ].
        -- intros g' w rest H. injection H; intros; subst. in_tac.
Qed.

Lemma fresh_list_deps (n : nat) : ∀ a : acc,
  acc_code_deps (snd (fresh_list n a)) = acc_code_deps a
  ∧ acc_apply_deps (snd (fresh_list n a)) = acc_apply_deps a
  ∧ length (fst (fresh_list n a)) = n.
Proof.
  induction n as [ | n IH]; intros a; cbn [fresh_list];
    [ split; [ reflexivity | split; reflexivity ] | ].
  destruct (fresh a) as [x a1] eqn:E.
  assert (Hd : acc_code_deps a1 = acc_code_deps a
               ∧ acc_apply_deps a1 = acc_apply_deps a).
  { unfold fresh in E. injection E as _ <-. split; reflexivity. }
  destruct Hd as [Hd1 Hd2]. destruct (IH a1) as (H1 & H2 & H3).
  destruct (fresh_list n a1) as [xs a2]. cbn [fst snd length] in *.
  split; [ congruence | split; [ congruence | rewrite H3; reflexivity ] ].
Qed.

Lemma pstep_non_tupled_witnesses (id : code_id) (ar : arity)
    (params returns : list node) (exn : node) (a : acc) :
  pstep a (snd (create_unknown_arity_non_tupled_call_witnesses id ar params
                  returns exn a))
  ∧ ∃ (w : node) (rest : list node),
      fst (create_unknown_arity_non_tupled_call_witnesses id ar params
             returns exn a) = w :: rest
      ∧ Fact_constructor w Field_code_id_of_call_witness (Node_code_id id)
        ∈ acc_facts (snd (create_unknown_arity_non_tupled_call_witnesses id
                            ar params returns exn a)).
Proof.
  pose proof (CCP.wstep_non_tupled_witnesses id ar params returns exn a)
    as Hw.
  unfold create_unknown_arity_non_tupled_call_witnesses in *. cbv zeta in *.
  set (groups := at_least_one_group _) in *.
  assert (Hg : ∃ g gs, groups = g :: gs).
  { unfold groups, at_least_one_group.
    destruct (group_by_parameter ar params) as [ | g gs];
      [ exists [], []; reflexivity | exists g, gs; reflexivity ]. }
  destruct (CCP.fresh_list_spec (length groups) a) as (Hf & Hn & Hm).
  destruct (fresh_list_deps (length groups) a) as (Hcd & Had & Hlen).
  destruct (fresh_list (length groups) a) as [ws b] eqn:E.
  cbn [fst snd] in Hf, Hn, Hm, Hcd, Had, Hlen, Hw |- *.
  destruct (witness_deps_spec id returns exn (combine groups ws) b)
    as (l & Hl & Hle & Hcd' & Had' & Hq & Hc & Hfirst).
  destruct Hg as (g & gs & Hgs).
  destruct ws as [ | w ws']; [ rewrite Hgs in Hlen; discriminate Hlen | ].
  split.
  - apply (pstep_gen a _ l Hw); [ rewrite Hl, Hf; reflexivity | exact Hq | | 
      congruence | congruence ].
    intros w' c Hin. specialize (Hc _ _ Hin).
    apply in_map_iff in Hc. destruct Hc as [[g' w''] [Heq Hin']].
    cbn in Heq. subst w''. apply in_combine_r in Hin'.
    destruct (Hm _ Hin') as (m & -> & H1 & H2). exists m.
    split; [ reflexivity | exact H1 ].
  - exists w, ws'. split; [ reflexivity | ].
    rewrite Hl. apply in_or_app. left.
    apply (Hfirst g w (combine gs ws')). rewrite Hgs. reflexivity.
Qed.

Lemma pstep_unknown_witnesses (id : code_id) (is_tupled : bool)
    (ar : arity) (params returns : list node) (exn : node) (a : acc) :
  pstep a (snd (create_unknown_arity_call_witnesses id is_tupled ar params
                  returns exn a))
  ∧ ∃ (w : node) (rest : list node),
      fst (create_unknown_arity_call_witnesses id is_tupled ar params
             returns exn a) = w :: rest
      ∧ Fact_constructor w Field_code_id_of_call_witness (Node_code_id id)
        ∈ acc_facts (snd (create_unknown_arity_call_witnesses id is_tupled
                            ar params returns exn a)).
Proof.
  unfold create_unknown_arity_call_witnesses. destruct is_tupled;
    [ apply pstep_tupled_witnesses | apply pstep_non_tupled_witnesses ].
Qed.

Lemma pstep_add_code_dep (a a' : acc) (id : code_id) (cd : code_dep) :
  pstep a a' -> cd_paired id cd (acc_facts a') ->
  pstep a (add_code_dep id cd a').
Proof.
  intros (W & I & P) Hcd.
  split; [ exact (CCP.wstep_trans _ _ _ W (CCP.wstep_add_code_dep id cd a'))
         | ].
  split; [ exact I | ].
  intros Hp. destruct (P Hp) as (H1 & H2 & H3 & H4).
  split; [ exact H1 | split; [ exact H2 | split ] ].
  - intros id' cd' Hin. cbn [add_code_dep acc_code_deps In] in Hin.
    destruct Hin as [Heq | Hin];
      [ injection Heq as <- <-; exact Hcd | exact (H3 _ _ Hin) ].
  - exact H4.
Qed.

Lemma pstep_prepare_binding (b : static_binding) (a : acc) :
  pstep a (prepare_binding b a).
Proof.
  destruct b as [id c | id | s const]; cbn [prepare_binding];
    [ | apply pstep_refl | apply pstep_refl ].
  unfold prepare_code.
  pose proof (pstep_fresh_list (length (code_result_kinds c)) a) as S1.
  destruct (fresh_list (length (code_result_kinds c)) a) as [returns a1].
  cbn [snd] in S1. cbv beta iota zeta.
  pose proof (pstep_fresh a1) as S2.
  destruct (fresh a1) as [exn a2]. cbn [snd] in S2. cbv beta iota zeta.
  pose proof (pstep_fresh a2) as S3.
  destruct (fresh a2) as [mc a3]. cbn [snd] in S3. cbv beta iota zeta.
  pose proof (pstep_fresh_list (length (code_params_kinds c)) a3) as S4.
  destruct (fresh_list (length (code_params_kinds c)) a3) as [params a4].
  cbn [snd] in S4. cbv beta iota zeta.
  destruct (pstep_known_witness id params returns exn a4) as [S5 H5].
  destruct (create_known_arity_call_witness id params returns exn a4)
    as [known a5].
  cbn [fst snd] in S5, H5. cbv beta iota zeta.
  destruct (pstep_unknown_witnesses id (code_is_tupled c)
              (code_params_arity c) params returns exn a5)
    as (S6 & w & rest & Hu & H6).
  destruct (create_unknown_arity_call_witnesses id (code_is_tupled c)
              (code_params_arity c) params returns exn a5)
    as [unknown a6].
  cbn [fst snd] in S6, Hu, H6. subst unknown. cbv beta iota zeta.
  assert (S7 : pstep a6 (add_fact (Fact_any_source (Node_code_id id)) a6)).
  { apply pstep_add_facts. plain_tac. }
  pose proof (pstep_trans _ _ _ S1 (pstep_trans _ _ _ S2
               (pstep_trans _ _ _ S3 (pstep_trans _ _ _ S4
                 (pstep_trans _ _ _ S5 (pstep_trans _ _ _ S6 S7))))))
    as S.
  apply (pstep_add_code_dep _ _ _ _ S).
  destruct S6 as (_ & I6 & _). destruct S7 as (_ & I7 & _).
  split; [ cbn [cd_known_arity_call_witness]; exact (I7 _ (I6 _ H5)) | ].
  exists w, rest. split; [ reflexivity | exact (I7 _ H6) ].
Qed.

#[local] Hint Resolve pstep_prepare_binding : pci.

(* ======================================================================== *)
(* The call witnesses of the apply deps                                     *)
(* ======================================================================== *)

(* Plain facts added, and the counter grows. *)
Definition grows (a a' : acc) : Prop :=
  (acc_next a <= acc_next a')%positive
  ∧ ∃ l, acc_facts a' = l ++ acc_facts a
         ∧ ∀ fct, fct ∈ l -> plain_fact fct = true.

Lemma grows_trans (a a' a'' : acc) :
  grows a a' -> grows a' a'' -> grows a a''.
Proof.
  intros [H1 (l1 & E1 & P1)] [H2 (l2 & E2 & P2)].
  split; [ lia | ]. exists (l2 ++ l1). split.
  - rewrite E2, E1, app_assoc. reflexivity.
  - intros fct Hin. apply in_app_or in Hin as [Hin | Hin]; auto.
Qed.

Lemma grows_same (a a' : acc) :
  acc_facts a' = acc_facts a -> (acc_next a <= acc_next a')%positive ->
  grows a a'.
Proof.
  intros Hf Hle. split; [ exact Hle | exists []; split ].
  - rewrite Hf. reflexivity.
  - intros fct [].
Qed.

Lemma grows_add_facts (l : list fact) (a : acc) :
  (∀ fct, fct ∈ l -> plain_fact fct = true) -> grows a (add_facts l a).
Proof.
  intros Hl. split; [ cbn; lia | exists l; split; [ reflexivity | exact Hl ] ].
Qed.

Lemma grows_note_simples (l : list simple) : ∀ a : acc,
  grows a (note_simples l a).
Proof.
  unfold note_simples. induction l as [ | s l IH]; intros a; cbn [fold_left].
  - apply grows_same; [ reflexivity | apply Pos.le_refl ].
  - refine (grows_trans _ _ _ _ (IH _)).
    destruct s; apply grows_same; cbn; (reflexivity || apply Pos.le_refl).
Qed.

Lemma grows_cond_alias (env : traverse_env) (from to_ : node) (a : acc) :
  grows a (cond_alias env from to_ a).
Proof.
  unfold cond_alias. destruct (env_current_code_id env);
    apply grows_add_facts; plain_tac.
Qed.

(* A node made after the witnesses that give a code id, by a step that
   adds plain facts, gives no code id. *)
Lemma widget_fresh (a a2 : acc) (n : positive) :
  CCP.wci_inv a -> grows a a2 -> (acc_next a <= n)%positive ->
  (n < acc_next a2)%positive -> widget_ok a2 (Node_made n).
Proof.
  intros [Hmade _] [_ (l & Hl & Hp)] Hn Hn2.
  exists n. split; [ reflexivity | split; [ exact Hn2 | ] ].
  intros c Hin. rewrite Hl in Hin. apply in_app_or in Hin as [Hin | Hin].
  - specialize (Hp _ Hin). discriminate Hp.
  - destruct (Hmade _ _ Hin) as (m & Hm & Hlt). injection Hm as <-. lia.
Qed.

Lemma known_widget_fresh (env : traverse_env) (ap : apply_expr)
    (returns : list node) (exn : node) (a : acc) :
  ∃ n,
    fst (make_known_arity_apply_widget env ap returns exn a) = Node_made n
    ∧ (acc_next a <= n)%positive
    ∧ (n < acc_next (snd (make_known_arity_apply_widget env ap returns exn
                            a)))%positive
    ∧ grows a (snd (make_known_arity_apply_widget env ap returns exn a)).
Proof.
  unfold make_known_arity_apply_widget. acc_cbn.
  exists (Pos.succ (Pos.succ (acc_next a))).
  split; [ reflexivity | split; [ lia | ] ].
  match goal with
  | |- context [note_simples ?l ?s] =>
    assert (Hs : acc_next s = Pos.succ (Pos.succ (Pos.succ (acc_next a))))
      by reflexivity;
    assert (G0 : grows a s) by (apply grows_same; [ reflexivity | cbn; lia ]);
    pose proof (grows_note_simples l s) as G1;
    set (s1 := note_simples l s) in *
  end.
  match goal with
  | |- context [cond_alias ?env ?f ?t (add_facts ?L s1)] =>
    assert (G2 : grows s1 (add_facts L s1)) by (apply grows_add_facts;
                                                 plain_tac);
    pose proof (grows_cond_alias env f t (add_facts L s1)) as G3
  end.
  pose proof (grows_trans _ _ _ G1 (grows_trans _ _ _ G2 G3)) as G.
  split; [ destruct G as [Hle _]; lia | ].
  exact (grows_trans _ _ _ G0 G).
Qed.

Lemma pstep_push_given (a0 a2 : acc) (d : apply_dep) :
  pstep a0 a2 -> (pinv a0 -> widget_ok a2 (ad_apply_call_witness d)) ->
  pstep a0 (push_apply_dep d a2).
Proof.
  intros (W & I & P) Hw.
  split; [ exact (CCP.wstep_trans _ _ _ W (CCP.wstep_push_apply_dep d a2))
         | ].
  split; [ exact I | ].
  intros Hp. destruct (P Hp) as (H1 & H2 & H3 & H4). specialize (Hw Hp).
  split; [ exact H1 | split; [ exact H2 | split; [ exact H3 | ] ] ].
  intros d' Hd'. cbn [push_apply_dep acc_apply_deps In] in Hd'.
  destruct Hd' as [<- | Hd']; [ exact Hw | exact (H4 _ Hd') ].
Qed.

Lemma pstep_add_apply_auto (env : traverse_env) (id : code_id)
    (callee w : node) (a : acc) :
  pstep a (add_apply env id callee w true a).
Proof.
  unfold add_apply. acc_cbn.
  apply pstep_push_given.
  - eapply pstep_plain; acc_cbn; [ reflexivity | lia | plain_tac
      | reflexivity | reflexivity ].
  - intros (Hwci & _). cbn [ad_apply_call_witness].
    apply (widget_fresh a); [ exact Hwci | | lia | acc_cbn; lia ].
    split; [ acc_cbn; lia | eexists; split; [ acc_cbn; reflexivity | ] ].
    plain_tac.
Qed.

Lemma pstep_add_apply_given (env : traverse_env) (id : code_id)
    (callee w : node) (a0 a : acc) :
  pstep a0 a -> (pinv a0 -> widget_ok a w) ->
  pstep a0 (add_apply env id callee w false a).
Proof.
  intros S H. unfold add_apply. cbv beta iota.
  apply pstep_push_given; [ exact S | exact H ].
Qed.

Lemma pstep_known_widget (env : traverse_env) (ap : apply_expr)
    (returns : list node) (exn : node) (a : acc) :
  pstep a (snd (make_known_arity_apply_widget env ap returns exn a)).
Proof. unfold make_known_arity_apply_widget. pauto. Qed.

Lemma pstep_unknown_apply_deps (returns : list node) (exn called : node)
    (aw : list (list simple * node)) (a : acc) :
  pstep a (unknown_arity_apply_deps returns exn called aw a).
Proof.
  revert a. induction aw as [ | [first witness] rest IH]; intros a;
    cbn [unknown_arity_apply_deps].
  - apply pstep_refl.
  - destruct rest as [ | [g nw] rest']; pauto.
Qed.

#[local] Hint Resolve pstep_known_widget pstep_unknown_apply_deps : pci.

Lemma pstep_unknown_widget (env : traverse_env) (ap : apply_expr)
    (returns : list node) (exn : node) (a : acc) :
  pstep a (snd (make_unknown_arity_apply_widget env ap returns exn a)).
Proof. unfold make_unknown_arity_apply_widget. pauto. Qed.

#[local] Hint Resolve pstep_unknown_widget : pci.

Lemma pstep_call_kind (env : traverse_env) (ap : apply_expr)
    (exn_arg : node) (return_args : list node) (a : acc) :
  pstep a (traverse_call_kind env ap exn_arg return_args a).
Proof.
  unfold traverse_call_kind. cbv zeta.
  destruct (ap_call_kind ap) as [id | | ]; [ | pauto | pauto ].
  pose proof (pstep_note_simple (ap_callee ap) a) as S0.
  set (a0 := note_simple (ap_callee ap) a) in *.
  pose proof (pstep_known_widget env ap return_args exn_arg a0) as S1.
  destruct (known_widget_fresh env ap return_args exn_arg a0)
    as (n & Hw & Hle & Hlt & G1).
  destruct (make_known_arity_apply_widget env ap return_args exn_arg a0)
    as [cw a1].
  cbn [fst snd] in S1, Hw, Hlt, G1. subst cw. cbv beta iota zeta.
  match goal with
  | |- context [add_fact ?f a1] =>
    assert (S2 : pstep a1 (add_fact f a1))
      by (apply pstep_add_facts; plain_tac);
    assert (G2 : grows a0 (add_fact f a1))
      by (apply (grows_trans _ a1); [ exact G1 | ];
          apply grows_add_facts; plain_tac);
    set (a2 := add_fact f a1) in *
  end.
  assert (S02 : pstep a0 a2) by exact (pstep_trans _ _ _ S1 S2).
  assert (Hw2 : pinv a0 -> widget_ok a2 (Node_made n)).
  { intros (Hwci & _). apply (widget_fresh a0 a2 n Hwci G2 Hle).
    unfold a2. acc_cbn. exact Hlt. }
  apply (pstep_trans _ _ _ S0).
  destruct (env_should_preserve_direct_calls env);
    try destruct (negb (among id (env_unit_code_ids env)));
    first
      [ apply pstep_add_apply_given; assumption
      | apply (pstep_trans _ _ _ S02); apply pstep_add_apply_auto
      | exact S02 ].
Qed.

#[local] Hint Resolve pstep_call_kind : pci.

Lemma pstep_traverse_apply (env : traverse_env) (ap : apply_expr) (a : acc) :
  pstep a (traverse_apply env ap a).
Proof. unfold traverse_apply. pauto. Qed.

Lemma pstep_apply_cont_deps (env : traverse_env) (ac : apply_cont)
    (a : acc) :
  pstep a (apply_cont_deps env ac a).
Proof. unfold apply_cont_deps. pauto. Qed.

Lemma pstep_traverse_switch (env : traverse_env) (scrutinee : simple)
    (arms : list (Z * apply_cont)) (a : acc) :
  pstep a (traverse_switch env scrutinee arms a).
Proof.
  unfold traverse_switch.
  apply (pstep_trans a (cond_any_usage env scrutinee a));
    [ apply pstep_cond_any_usage | ].
  apply pstep_fold. intros [i ac] b _. apply pstep_apply_cont_deps.
Qed.

Lemma pstep_exn_handler_deps (env : traverse_env) (h : continuation_handler)
    (a : acc) :
  pstep a (exn_handler_deps env h a).
Proof. unfold exn_handler_deps. destruct h as [[ | p ps] md body]; pauto. Qed.

Lemma pstep_traverse :
  (∀ e env a, pstep a (traverse env e a))
  ∧ (∀ h env a, pstep a (traverse_handler env h a)).
Proof.
  apply FlambdaReaperFlowProofs.expr_handler_ind.
  - intros x kind d body IH env a. cbn [traverse].
    exact (pstep_trans _ _ _ (pstep_traverse_named env x d a) (IH _ _)).
  - intros bindings body IHc IH env a. cbn [traverse]. cbv zeta.
    eapply pstep_trans; [ | apply IH ].
    eapply pstep_trans; [ | apply pstep_fold ].
    + eapply pstep_trans; [ | apply pstep_fold ].
      * apply pstep_fold. intros b a' _. apply pstep_prepare_binding.
      * intros b a' _. apply pstep_traverse_static_binding.
    + intros [id c | id | s const] a' Hin; cbn [traverse_binding];
        [ | apply pstep_refl | apply pstep_refl ].
      destruct c as [params mc ret exn md cbody]. cbn [traverse_code].
      destruct (lookup id (acc_code_deps a')) as [cd | ];
        [ | apply pstep_refl ].
      eapply pstep_trans;
        [ | apply (IHc id (Code params mc ret exn md cbody) Hin) ].
      apply pstep_add_facts. plain_tac.
  - intros k h body IHh IH env a. cbn [traverse]. cbv zeta.
    eapply pstep_trans; [ | apply IH ].
    eapply pstep_trans; [ | apply pstep_exn_handler_deps ].
    apply IHh.
  - intros handlers body IHh IH env a. cbn [traverse]. cbv zeta.
    eapply pstep_trans; [ | apply IH ].
    apply pstep_fold. intros [k h] a' Hin. apply (IHh k h Hin).
  - intros ap env a. apply pstep_traverse_apply.
  - intros ac env a. apply pstep_apply_cont_deps.
  - intros scrutinee arms env a. apply pstep_traverse_switch.
  - intros env a. apply pstep_refl.
  - intros params md handler IH env a. cbn [traverse_handler]. apply IH.
Qed.

(* ======================================================================== *)
(* The delayed deps                                                         *)
(* ======================================================================== *)

Lemma pinv_initial : pinv FlambdaReaperFlowProofs.initial_acc.
Proof.
  split; [ split | split; [ | split ] ].
  - intros w c H. cbn in H. destruct H as [H | [H | []]]; discriminate H.
  - intros w c c' H. cbn in H. destruct H as [H | [H | []]]; discriminate H.
  - intros fct H. cbn in H. destruct H as [<- | [<- | []]]; reflexivity.
  - intros id cd [].
  - intros d [].
Qed.

(* The accumulator of the unit before the delayed deps. *)
Definition before_resolve (flag : reaper_preserve_direct_calls)
    (u : unit_interface) (e : expr) : acc :=
  add_fact (Fact_any_usage (Node_made 1))
    (traverse (FlambdaReaperFlowProofs.initial_env flag u e) e
       FlambdaReaperFlowProofs.initial_acc).

Lemma pinv_before_resolve (flag : reaper_preserve_direct_calls)
    (u : unit_interface) (e : expr) :
  pinv (before_resolve flag u e).
Proof.
  unfold before_resolve.
  pose proof (proj1 pstep_traverse e
                (FlambdaReaperFlowProofs.initial_env flag u e)
                FlambdaReaperFlowProofs.initial_acc) as S.
  match goal with
  | |- pinv (add_fact ?f ?b) =>
    assert (S2 : pstep b (add_fact f b))
      by (apply pstep_add_facts; plain_tac)
  end.
  exact (proj2 (proj2 (pstep_trans _ _ _ S S2)) pinv_initial).
Qed.

(* The facts of a closure dep of code with a code dep. *)
Definition closure_facts (d : closure_dep) (cd : code_dep) : list fact :=
  Fact_propagate (Node_code_id (cld_closure_code_id d)) (cd_my_closure cd)
    (cld_let_bound_name_of_the_closure d)
  :: Fact_constructor (cld_let_bound_name_of_the_closure d)
       (Field_call_witness Known_arity_code_pointer)
       (cd_known_arity_call_witness cd)
  :: match cd_unknown_arity_call_witnesses cd with
     | witness :: _ =>
       [Fact_constructor (cld_let_bound_name_of_the_closure d)
          (Field_call_witness Unknown_arity_code_pointer) witness]
     | [] => []
     end.

Lemma add_closure_dep_some (cds : finite_map code_dep) (d : closure_dep)
    (cd : code_dep) (a : acc) :
  lookup (cld_closure_code_id d) cds = Some cd ->
  add_closure_dep cds d a = add_facts (closure_facts d cd) a.
Proof.
  intros H. unfold add_closure_dep. cbv zeta. rewrite H. reflexivity.
Qed.

Lemma add_closure_dep_deps (cds : finite_map code_dep) (d : closure_dep)
    (a : acc) :
  acc_code_deps (add_closure_dep cds d a) = acc_code_deps a
  ∧ acc_closure_deps (add_closure_dep cds d a) = acc_closure_deps a
  ∧ incl (acc_facts a) (acc_facts (add_closure_dep cds d a)).
Proof.
  unfold add_closure_dep. cbv zeta.
  destruct (lookup (cld_closure_code_id d) cds); acc_cbn;
    (split; [ reflexivity | split; [ reflexivity | ] ]);
    intros x Hx; apply in_or_app; right; exact Hx.
Qed.

Lemma closure_fold_deps (cds : finite_map code_dep) (l : list closure_dep) :
  ∀ a : acc,
    acc_code_deps (List.fold_left (fun a d => add_closure_dep cds d a) l a)
    = acc_code_deps a
    ∧ acc_closure_deps (List.fold_left (fun a d => add_closure_dep cds d a) l a)
      = acc_closure_deps a
    ∧ incl (acc_facts a)
        (acc_facts (List.fold_left (fun a d => add_closure_dep cds d a) l a)).
Proof.
  induction l as [ | d l IH]; intros a; cbn [List.fold_left].
  - split; [ reflexivity | split; [ reflexivity | apply incl_refl ] ].
  - destruct (add_closure_dep_deps cds d a) as (H1 & H2 & H3).
    destruct (IH (add_closure_dep cds d a)) as (H4 & H5 & H6).
    split; [ congruence | split; [ congruence | exact (incl_tran H3 H6) ] ].
Qed.

Lemma closure_fold_facts (cds : finite_map code_dep) (l : list closure_dep) :
  ∀ a : acc,
  (∀ d, d ∈ l -> ∃ cd, lookup (cld_closure_code_id d) cds = Some cd) ->
  (∀ fct,
     fct
     ∈ acc_facts (List.fold_left (fun a d => add_closure_dep cds d a) l a) ->
     fct ∈ acc_facts a
     ∨ ∃ d cd, d ∈ l ∧ lookup (cld_closure_code_id d) cds = Some cd
               ∧ fct ∈ closure_facts d cd)
  ∧ (∀ d cd, d ∈ l -> lookup (cld_closure_code_id d) cds = Some cd ->
       incl (closure_facts d cd)
         (acc_facts (List.fold_left (fun a d => add_closure_dep cds d a) l a))).
Proof.
  induction l as [ | d l IH]; intros a Hl; cbn [List.fold_left].
  - split; [ auto | intros d cd [] ].
  - destruct (Hl d (or_introl eq_refl)) as [cd Hcd].
    rewrite (add_closure_dep_some cds d cd a Hcd).
    destruct (IH (add_facts (closure_facts d cd) a)
                (fun d' H => Hl d' (or_intror H))) as (H1 & H3).
    destruct (closure_fold_deps cds l (add_facts (closure_facts d cd) a))
      as (_ & _ & H2).
    split.
    + intros fct Hin.
      destruct (H1 _ Hin) as [Hin' | (d' & cd' & Hd' & Hcd' & Hin')].
      * cbn [acc_facts add_facts] in Hin'.
        apply in_app_or in Hin' as [Hin' | Hin'].
        -- right. exists d, cd.
           split; [ left; reflexivity | split; assumption ].
        -- left. exact Hin'.
      * right. exists d', cd'.
        split; [ right; exact Hd' | split; assumption ].
    + intros d' cd' [<- | Hd'] Hcd'.
      * rewrite Hcd in Hcd'. injection Hcd' as <-. intros x Hx. apply H2.
        cbn [acc_facts add_facts]. apply in_or_app. left. exact Hx.
      * exact (H3 d' cd' Hd' Hcd').
Qed.

Lemma resolve_deps (syms : list symbol) (a : acc) :
  acc_code_deps (resolve_delayed_deps syms a) = acc_code_deps a
  ∧ acc_closure_deps (resolve_delayed_deps syms a) = acc_closure_deps a
  ∧ incl (acc_facts a) (acc_facts (resolve_delayed_deps syms a)).
Proof.
  unfold resolve_delayed_deps. cbv zeta.
  match goal with
  | |- context [List.fold_left ?f (acc_closure_deps ?b) ?b] =>
    destruct (closure_fold_deps (acc_code_deps a) (acc_closure_deps b) b)
      as (H1 & H2 & H3)
  end.
  acc_cbn. acc_cbn_in H1. acc_cbn_in H2. acc_cbn_in H3.
  split; [ exact H1 | split; [ exact H2 | ] ].
  intros x Hx. apply in_or_app. right. apply H3. apply in_or_app. right.
  exact Hx.
Qed.

Lemma resolve_facts (syms : list symbol) (a : acc) :
  (∀ d, d ∈ acc_closure_deps a ->
     ∃ cd, lookup (cld_closure_code_id d) (acc_code_deps a) = Some cd) ->
  (∀ fct, fct ∈ acc_facts (resolve_delayed_deps syms a) ->
     fct ∈ acc_facts a
     ∨ fct ∈ flat_map (apply_dep_facts (acc_code_deps a)) (acc_apply_deps a)
     ∨ (∃ s, fct = Fact_any_source (Node_symbol s))
     ∨ ∃ d cd, d ∈ acc_closure_deps a
               ∧ lookup (cld_closure_code_id d) (acc_code_deps a) = Some cd
               ∧ fct ∈ closure_facts d cd)
  ∧ (∀ d cd, d ∈ acc_closure_deps a ->
       lookup (cld_closure_code_id d) (acc_code_deps a) = Some cd ->
       incl (closure_facts d cd) (acc_facts (resolve_delayed_deps syms a))).
Proof.
  intros Hl. unfold resolve_delayed_deps. cbv zeta.
  match goal with
  | |- context [List.fold_left ?f (acc_closure_deps ?b) ?b] =>
    destruct (closure_fold_facts (acc_code_deps a) (acc_closure_deps b) b
                Hl) as (H1 & H3)
  end.
  acc_cbn. split.
  - intros fct Hin. apply in_app_or in Hin as [Hin | Hin].
    + right. right. left. apply in_map_iff in Hin as (s & Hs & _).
      exists s. symmetry. exact Hs.
    + destruct (H1 _ Hin) as [Hin' | (d & cd & Hd & Hcd & Hin')].
      * acc_cbn_in Hin'. apply in_app_or in Hin' as [Hin' | Hin'];
          [ right; left; exact Hin' | left; exact Hin' ].
      * right. right. right. exists d, cd. auto.
  - intros d cd Hd Hcd x Hx. apply in_or_app. right.
    exact (H3 d cd Hd Hcd x Hx).
Qed.

Lemma constructor_in_facts (l : list fact) (b : node) (f : field) (c : node) :
  Fact_constructor b f c ∈ l -> (b, f, c) ∈ f_constructor (facts_of_list l).
Proof.
  intros H. cbn [facts_of_list f_constructor]. apply in_flat_map.
  exists (Fact_constructor b f c). split; [ exact H | left; reflexivity ].
Qed.

Lemma any_source_of_facts (l : list fact) (x : node) :
  mem_node x (f_any_source (facts_of_list l)) = true ->
  Fact_any_source x ∈ l.
Proof.
  intros H. apply RSP.mem_node_In in H.
  cbn [facts_of_list f_any_source] in H.
  apply in_flat_map in H as (fct & Hin & H).
  destruct fct; cbn in H; try contradiction.
  destruct H as [<- | []]. exact Hin.
Qed.

Lemma any_source_in_facts (l : list fact) (x : node) :
  Fact_any_source x ∈ l ->
  mem_node x (f_any_source (facts_of_list l)) = true.
Proof.
  intros H. apply RSP.mem_node_In. cbn [facts_of_list f_any_source].
  apply in_flat_map. exists (Fact_any_source x).
  split; [ exact H | left; reflexivity ].
Qed.

(* The facts of an apply dep: no constructor, and any source only of its
   call witness. *)
Lemma apply_dep_facts_shape (cds : finite_map code_dep) (d : apply_dep)
    (fct : fact) :
  fct ∈ apply_dep_facts cds d ->
  (∀ b f c, fct <> Fact_constructor b f c)
  ∧ (∀ x, fct = Fact_any_source x -> x = ad_apply_call_witness d).
Proof.
  unfold apply_dep_facts, alias_for_caller. cbv zeta. intros H.
  destruct (lookup (ad_apply_code_id d) cds);
    destruct (ad_function_containing_apply_expr d); psplit H; subst fct;
    (split;
     [ intros ? ? ? Heq; discriminate Heq
     | intros ? Heq;
       first [ discriminate Heq | injection Heq; intros; subst; reflexivity ]
     ]).
Qed.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

Lemma traverse_unit_acc_eq (flag : reaper_preserve_direct_calls)
    (u : unit_interface) (e : expr) :
  traverse_unit_acc flag u e
  = resolve_delayed_deps (static_names symbols_of_binding e)
      (before_resolve flag u e).
Proof. reflexivity. Qed.

Lemma closures_resolved_some (flag : reaper_preserve_direct_calls)
    (u : unit_interface) (e : expr) :
  closures_resolved flag u e = true ->
  ∀ d, d ∈ acc_closure_deps (before_resolve flag u e) ->
    ∃ cd, lookup (cld_closure_code_id d)
            (acc_code_deps (before_resolve flag u e)) = Some cd.
Proof.
  intros Hres d Hd. unfold closures_resolved, unit_code_deps in Hres.
  rewrite traverse_unit_acc_eq in Hres.
  destruct (resolve_deps (static_names symbols_of_binding e)
              (before_resolve flag u e)) as (Ecd & Ecl & _).
  rewrite Ecd, Ecl in Hres. rewrite forallb_forall in Hres.
  specialize (Hres d Hd).
  destruct (lookup (cld_closure_code_id d)
              (acc_code_deps (before_resolve flag u e))) as [cd | ];
    [ exists cd; reflexivity | discriminate Hres ].
Qed.

Theorem witnesses_paired_resolved : witnesses_paired_resolved_statement.
Proof.
  intros flag u e Hres.
  pose proof (closures_resolved_some flag u e Hres) as Hl.
  pose proof (pinv_before_resolve flag u e) as Hp.
  set (A := before_resolve flag u e) in *.
  set (syms := static_names symbols_of_binding e).
  assert (Hunit : traverse_unit flag u e
                  = facts_of_list (acc_facts (resolve_delayed_deps syms A)))
    by reflexivity.
  destruct Hp as (Hwci & Hquiet & Hcds & Hads).
  destruct (resolve_facts syms A Hl) as (Hfacts & Hclos).
  destruct (resolve_deps syms A) as (_ & _ & Hincl).
  rewrite Hunit. unfold witnesses_paired. apply forallb_forall.
  intros [[b rel] w] Hin. cbv beta iota.
  destruct (field_eqb rel (Field_call_witness Known_arity_code_pointer))
    eqn:Erel; [ | reflexivity ].
  apply RSP.field_eqb_eq in Erel. subst rel. cbn [negb orb].
  apply CCP.f_constructor_facts_of_list in Hin.
  destruct (Hfacts _ Hin)
    as [H | [H | [(s & H) | (d & cd & Hd & Hcd & H)]]].
  - specialize (Hquiet _ H). cbn in Hquiet. discriminate Hquiet.
  - apply in_flat_map in H as (d' & _ & H).
    destruct (apply_dep_facts_shape _ _ _ H) as [Hc _].
    destruct (Hc _ _ _ eq_refl).
  - discriminate H.
  - unfold closure_facts in H.
    destruct H as [H | [H | H]]; [ discriminate H | | ].
    2: { destruct (cd_unknown_arity_call_witnesses cd);
           [ destruct H | destruct H as [H | []]; congruence ]. }
    injection H as Hb Hw. subst b w.
    pose proof (FlambdaMapProofs.lookup_in _ _ _ Hcd) as Hin_cd.
    destruct (Hcds _ _ Hin_cd) as (HK & w' & rest & Hu & HU).
    destruct (proj1 Hwci _ _ HK) as (nk & Enk & _).
    apply andb_true_intro. split.
    + destruct (mem_node (cd_known_arity_call_witness cd)
                  (f_any_source
                     (facts_of_list (acc_facts (resolve_delayed_deps syms A)))))
        eqn:Ea; [ exfalso | reflexivity ].
      apply any_source_of_facts in Ea.
      destruct (Hfacts _ Ea)
        as [H | [H | [(s & H) | (d' & cd' & _ & _ & H)]]].
      * specialize (Hquiet _ H). rewrite Enk in Hquiet. cbn in Hquiet.
        discriminate Hquiet.
      * apply in_flat_map in H as (d' & Hd' & H).
        destruct (apply_dep_facts_shape _ _ _ H) as [_ Hs].
        specialize (Hs _ eq_refl).
        destruct (Hads _ Hd') as (m & Em & _ & Hno).
        apply (Hno (Node_code_id (cld_closure_code_id d))).
        rewrite <- Em, <- Hs. exact HK.
      * injection H as H. rewrite Enk in H. discriminate H.
      * unfold closure_facts in H.
        destruct H as [H | [H | H]]; [ discriminate H | discriminate H | ].
        destruct (cd_unknown_arity_call_witnesses cd');
          [ destruct H | destruct H as [H | []]; discriminate H ].
    + apply forallb_forall. intros [[w2 rel2] c] Hin2. cbv beta iota.
      destruct (node_eqb w2 (cd_known_arity_call_witness cd)
                && field_eqb rel2 Field_code_id_of_call_witness) eqn:E;
        [ | reflexivity ].
      apply andb_prop in E as [E1 E2]. apply RSP.node_eqb_eq in E1.
      apply RSP.field_eqb_eq in E2. subst w2 rel2. cbn [negb orb].
      assert (Hc : c = Node_code_id (cld_closure_code_id d)).
      { apply (CCP.traverse_unit_witness_code_ids flag u e
                 (cd_known_arity_call_witness cd)
                 (Node_code_id (cld_closure_code_id d)) c);
          rewrite Hunit; [ apply constructor_in_facts, Hincl, HK | ].
        exact Hin2. }
      subst c.
      unfold alloc_unknown_code. apply existsb_exists.
      exists (cld_let_bound_name_of_the_closure d,
              Field_call_witness Unknown_arity_code_pointer, w').
      split.
      * apply constructor_in_facts. apply (Hclos d cd Hd Hcd).
        unfold closure_facts. rewrite Hu. right. right. left. reflexivity.
      * rewrite RSP.node_eqb_refl, RSP.field_eqb_refl. cbn [andb].
        apply existsb_exists.
        exists (w', Field_code_id_of_call_witness,
                Node_code_id (cld_closure_code_id d)).
        split; [ apply constructor_in_facts, Hincl, HU | ].
        rewrite RSP.node_eqb_refl, RSP.field_eqb_refl, RSP.node_eqb_refl.
        reflexivity.
Qed.

Theorem read_link_of_tables_resolved :
  read_link_of_tables_resolved_statement.
Proof.
  intros flag is_local u e T cc up r F1 Hfrag Hc Hcc Hres Hok Hcalls.
  exact (RP.read_link_of_tables flag is_local u e T cc up r F1 Hfrag Hc Hcc
           (witnesses_paired_resolved flag u e Hres) Hok Hcalls).
Qed.

Theorem read_tables_upx_link_resolved :
  read_tables_upx_link_resolved_statement.
Proof.
  intros flag is_local u e T T1 cc up r F1 Hfrag Hc Hlr Hcc Hres Hl Hok Hw
    Hcalls.
  exact (RP.read_tables_upx_link flag is_local u e T T1 cc up r F1 Hfrag Hc
           Hlr Hcc (witnesses_paired_resolved flag u e Hres) Hl Hok Hw
           Hcalls).
Qed.

Lemma forallb_false_ex {A : Type} (f : A -> bool) (l : list A) :
  forallb f l = false -> ∃ x, x ∈ l ∧ f x = false.
Proof.
  induction l as [ | x l IH]; cbn; [ discriminate | ].
  intros H. destruct (f x) eqn:E; cbn in H.
  - destruct (IH H) as (y & Hy & Hf).
    exists y. split; [ right; exact Hy | exact Hf ].
  - exists x. split; [ left; reflexivity | exact E ].
Qed.

(* A closure of code with no code dep: one witness, with any source. *)
Lemma add_closure_dep_none (cds : finite_map code_dep) (d : closure_dep)
    (a : acc) :
  lookup (cld_closure_code_id d) cds = None ->
  Fact_any_source (Node_made (acc_next a))
    ∈ acc_facts (add_closure_dep cds d a)
  ∧ Fact_constructor (cld_let_bound_name_of_the_closure d)
      (Field_call_witness Known_arity_code_pointer) (Node_made (acc_next a))
    ∈ acc_facts (add_closure_dep cds d a).
Proof.
  intros H. unfold add_closure_dep. cbv zeta. rewrite H. acc_cbn.
  split; [ left; reflexivity | right; left; reflexivity ].
Qed.

Lemma closure_fold_none (cds : finite_map code_dep) (l : list closure_dep) :
  ∀ (a : acc) (d : closure_dep), d ∈ l ->
  lookup (cld_closure_code_id d) cds = None ->
  ∃ w,
    Fact_any_source w
      ∈ acc_facts (List.fold_left (fun a d => add_closure_dep cds d a) l a)
    ∧ Fact_constructor (cld_let_bound_name_of_the_closure d)
        (Field_call_witness Known_arity_code_pointer) w
      ∈ acc_facts (List.fold_left (fun a d => add_closure_dep cds d a) l a).
Proof.
  induction l as [ | d' l IH]; intros a d Hd Hnone; [ destruct Hd | ].
  cbn [List.fold_left].
  destruct Hd as [<- | Hd]; [ | exact (IH _ d Hd Hnone) ].
  destruct (closure_fold_deps cds l (add_closure_dep cds d' a))
    as (_ & _ & Hincl).
  destruct (add_closure_dep_none cds d' a Hnone) as [H1 H2].
  exists (Node_made (acc_next a)).
  split; [ exact (Hincl _ H1) | exact (Hincl _ H2) ].
Qed.

Theorem witnesses_unpaired_unresolved :
  witnesses_unpaired_unresolved_statement.
Proof.
  intros flag u e Hres.
  unfold closures_resolved, unit_code_deps in Hres.
  rewrite traverse_unit_acc_eq in Hres.
  set (A := before_resolve flag u e) in *.
  set (syms := static_names symbols_of_binding e) in *.
  destruct (resolve_deps syms A) as (Ecd & Ecl & _).
  rewrite Ecd, Ecl in Hres.
  apply forallb_false_ex in Hres as (d & Hd & Hn).
  destruct (lookup (cld_closure_code_id d) (acc_code_deps A)) eqn:Hnone;
    [ discriminate Hn | ].
  assert (Hw : ∃ w,
            Fact_any_source w ∈ acc_facts (resolve_delayed_deps syms A)
            ∧ Fact_constructor (cld_let_bound_name_of_the_closure d)
                (Field_call_witness Known_arity_code_pointer) w
              ∈ acc_facts (resolve_delayed_deps syms A)).
  { unfold resolve_delayed_deps. cbv zeta.
    match goal with
    | |- context [List.fold_left ?f (acc_closure_deps ?b) ?b] =>
      destruct (closure_fold_none (acc_code_deps A) (acc_closure_deps b) b
                  d Hd Hnone) as (w & H1 & H2)
    end.
    exists w. acc_cbn. split; apply in_or_app; right; assumption. }
  destruct Hw as (w & H1 & H2).
  assert (Hunit : traverse_unit flag u e
                  = facts_of_list (acc_facts (resolve_delayed_deps syms A)))
    by reflexivity.
  rewrite Hunit.
  destruct (witnesses_paired _) eqn:Ep; [ exfalso | reflexivity ].
  unfold witnesses_paired in Ep. rewrite forallb_forall in Ep.
  specialize (Ep _ (constructor_in_facts _ _ _ _ H2)). cbv beta iota in Ep.
  rewrite RSP.field_eqb_refl, (any_source_in_facts _ _ H1) in Ep.
  cbn [negb orb andb] in Ep. discriminate Ep.
Qed.

(* ======================================================================== *)
(* The link read off the usages                                             *)
(* ======================================================================== *)

Theorem upx_usage_link_of_tables : upx_usage_link_of_tables_statement.
Proof.
  intros flag is_local u e T cc up Hslots Hfrag Hc Hcc.
  unfold upx_usage_link. apply forallb_forall. intros ap Hlive.
  destruct (ap_callee ap) as [f | s | k] eqn:Ecallee; try reflexivity.
  destruct (ap_call_kind ap) eqn:Ekind; try reflexivity.
  apply forallb_forall. intros [[x rel] w] Hin. cbv beta iota.
  destruct (field_eqb rel (Field_call_witness Unknown_arity_code_pointer)
            && (mem_pair x (Node_variable f) (t_usages T)
                || mem_node x (t_any_usage T))) eqn:E; [ | reflexivity ].
  apply andb_prop in E as [Erel Ex]. apply RSP.field_eqb_eq in Erel.
  subst rel. cbn [negb orb].
  apply forallb_forall. intros [[w' rel'] c] Hin'. cbv beta iota.
  destruct (node_eqb w' w && field_eqb rel' Field_code_id_of_call_witness)
    eqn:E'; [ | reflexivity ].
  apply andb_prop in E' as [Ew Erel']. apply RSP.node_eqb_eq in Ew.
  apply RSP.field_eqb_eq in Erel'. subst w' rel'. cbn [negb orb].
  destruct c as [v | s | id | | m]; try reflexivity.
  destruct (up id); [ cbn [negb orb] | reflexivity ].
  apply (RP.unknown_usage_in_table flag is_local u e T cc ap f x id Hslots
           Hfrag Hc Hcc Hlive Ecallee Ekind).
  - apply orb_prop in Ex. exact Ex.
  - unfold alloc_unknown_code. apply existsb_exists.
    exists (x, Field_call_witness Unknown_arity_code_pointer, w).
    split; [ exact Hin | ].
    rewrite RSP.node_eqb_refl, RSP.field_eqb_refl. cbn [andb].
    apply existsb_exists.
    exists (w, Field_code_id_of_call_witness, Node_code_id id).
    split; [ exact Hin' | ].
    rewrite RSP.node_eqb_refl, RSP.field_eqb_refl, RSP.node_eqb_refl.
    reflexivity.
Qed.

Theorem usage_link_any_source_example :
  usage_link_any_source_example_statement.
Proof.
  unfold usage_link_any_source_example_statement. cbv zeta.
  destruct RP.read_any_source_callee_example
    as (_ & _ & _ & _ & _ & _ & _ & _ & _ & _ & _ & Hup & _).
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | exact Hup ].
Qed.

(* ======================================================================== *)
(* The calls in code with a use                                             *)
(* ======================================================================== *)

Lemma live_calls_ext (used used' : code_id -> bool) :
  (∀ c, used c = used' c) ->
  ∀ e, live_calls used e = live_calls used' e.
Proof.
  intros H.
  assert (Hfm : ∀ (A : Type) (g g' : A -> list apply_expr) (l : list A),
             (∀ x, x ∈ l -> g x = g' x) -> flat_map g l = flat_map g' l).
  { intros A g g' l. induction l as [ | x l IH]; intros Hl; cbn;
      [ reflexivity | ].
    rewrite (Hl x (or_introl eq_refl)), IH; [ reflexivity | ].
    intros y Hy. exact (Hl y (or_intror Hy)). }
  enough (Hall : (∀ e, live_calls used e = live_calls used' e)
                 ∧ (∀ h, handler_live_calls used h
                         = handler_live_calls used' h))
    by exact (proj1 Hall).
  apply FlambdaReaperFlowProofs.expr_handler_ind.
  - intros x kind d body IH. cbn [live_calls]. exact IH.
  - intros bindings body IHc IH. cbn [live_calls]. rewrite IH.
    f_equal. apply Hfm. intros [id c | id | s const] Hin;
      cbn [binding_live_calls]; [ | reflexivity | reflexivity ].
    destruct c as [params mc ret exn md cbody]. rewrite H.
    destruct (used' id); [ | reflexivity ].
    exact (IHc id (Code params mc ret exn md cbody) Hin).
  - intros k h body IHh IH. cbn [live_calls]. rewrite IHh, IH. reflexivity.
  - intros handlers body IHh IH. cbn [live_calls]. rewrite IH. f_equal.
    apply Hfm. intros [k h] Hin. exact (IHh k h Hin).
  - intros ap. reflexivity.
  - intros ac. reflexivity.
  - intros scrutinee arms. reflexivity.
  - reflexivity.
  - intros params md handler IH. exact IH.
Qed.

Theorem live_calls_used : live_calls_used_statement.
Proof.
  intros flag is_local u e T Hloc Hleast.
  apply live_calls_ext. intros c.
  pose proof (FlambdaReaperWrapperShapeProofs.traverse_used_code_ids flag
                is_local u e T Hloc Hleast) as Hu.
  pose proof (FlambdaReaperSolutionProofs.check_closed_sound is_local _ _
                (proj1 Hleast)) as Hcl.
  destruct (mem_node (Node_code_id c) (t_has_usage T)) eqn:Eh.
  - unfold FlambdaReaperWrapperSpec.check_used_code_ids in Hu.
    rewrite forallb_forall in Hu.
    symmetry. exact (Hu _ (proj1 (RSP.mem_node_In _ _) Eh)).
  - destruct (mem_node (Node_code_id c) (t_any_usage T)) eqn:Ea;
      [ | reflexivity ].
    pose proof (has_usage_any _ _ _ Hcl (Node_code_id c) Ea) as Hh.
    change (mem_node (Node_code_id c) (t_has_usage T) = true) in Hh.
    rewrite Hh in Eh. discriminate Eh.
Qed.

Theorem read_link_of_tables_used : read_link_of_tables_used_statement.
Proof.
  intros flag is_local u e T cc up r F1 Hloc Hfrag Hleast Hcc Hres Hok
    Hcalls.
  apply (read_link_of_tables_resolved flag is_local u e T cc up r F1 Hfrag
           (proj1 Hleast) Hcc Hres Hok).
  intros ap f Hap Hcallee Hkind Hn.
  rewrite <- (live_calls_used flag is_local u e T Hloc Hleast).
  exact (Hcalls ap f Hap Hcallee Hkind Hn).
Qed.

(* ======================================================================== *)
(* A closure of code that the unit does not bind                            *)
(* ======================================================================== *)

Section ExternalClosure.

Local Abbreviation e := ExternalClosureExample.unit_expr.
Local Abbreviation T := ExternalClosureExample.tables.

Lemma external_calls :
  FlambdaReaperFixFailsSpec.calls_of e
  = [ExternalClosureExample.call_63; ExternalClosureExample.call_60].
Proof. vm_compute. reflexivity. Qed.

Lemma external_live :
  live_calls (fun c => mem_node (Node_code_id c) (t_any_usage T)) e
  = [ExternalClosureExample.call_63; ExternalClosureExample.call_60].
Proof. vm_compute. reflexivity. Qed.

Lemma external_no_any_source :
  mem_node (Node_variable 63%positive) (t_any_source T) = false.
Proof. vm_compute. reflexivity. Qed.

End ExternalClosure.

Theorem external_closure_example : external_closure_example_statement.
Proof.
  unfold external_closure_example_statement. cbv zeta.
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split.
  - intros ap f Hap Hc Hk _. rewrite external_calls in Hap.
    destruct Hap as [<- | [<- | []]].
    + unfold ExternalClosureExample.call_63 in Hc. cbn in Hc.
      injection Hc as <-. rewrite external_live.
      split; [ left; reflexivity | exact external_no_any_source ].
    + unfold ExternalClosureExample.call_60 in Hk. cbn in Hk.
      discriminate Hk.
  - repeat match goal with |- _ ∧ _ => split end; vm_compute; reflexivity.
Qed.

(* ======================================================================== *)
(* The statements from the tables of the unit                               *)
(* ======================================================================== *)

Ltac read_of_tables thm :=
  hnf; intros; eapply thm; try eassumption;
  refine (read_link_of_tables_resolved _ _ _ _ _ _ _ _ _ _ _ _ _ _ _);
  first
    [ eassumption
    | match goal with H : calls_live _ _ _ |- _ => exact H end ].

Theorem rebuild_repr_upx_tables_refines_cc :
  rebuild_repr_upx_tables_refines_cc_statement.
Proof. read_of_tables RP.rebuild_repr_upx_read_refines_cc. Qed.

Theorem rebuild_repr_upx_tables_observably :
  rebuild_repr_upx_tables_observably_statement.
Proof. read_of_tables RP.rebuild_repr_upx_read_observably. Qed.

Theorem rebuild_repr_upx_tables_local :
  rebuild_repr_upx_tables_local_statement.
Proof. read_of_tables RP.rebuild_repr_upx_read_local. Qed.

Theorem rebuild_repr_upx_tables_with_types_refines_cc :
  rebuild_repr_upx_tables_with_types_refines_cc_statement.
Proof. read_of_tables RP.rebuild_repr_upx_read_with_types_refines_cc. Qed.

Theorem rebuild_repr_upx_tables_with_types_local :
  rebuild_repr_upx_tables_with_types_local_statement.
Proof. read_of_tables RP.rebuild_repr_upx_read_with_types_local. Qed.

Theorem rebuild_repr_upx_tables_with_types_observably :
  rebuild_repr_upx_tables_with_types_observably_statement.
Proof. read_of_tables RP.rebuild_repr_upx_read_with_types_observably. Qed.
